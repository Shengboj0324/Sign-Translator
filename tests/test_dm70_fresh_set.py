"""scripts/dm70_fresh_set.py: near-duplicate tests, day split, draw with refusals, keyed-hash protected sets, and an end-to-end build on
a synthetic local store (every pin replaced by synthetic bytes). No real store is read."""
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

SECRET = b"s" * 40


def toks(text):
    return tuple(F.text_key(text).split())


def idx(*texts):
    return F.NearIndex(toks(t) for t in texts)


# ---- near-duplicates -----------------------------------------------------------------------------------------------------------------

def test_near_index_reasons():
    i = idx("the cat sat on the mat today", "a b")
    assert i.match(toks("The cat sat on the mat today!")) == "exact"
    assert i.match(toks("the dog sat on the mat today")) == "one-edit"            # substitution
    assert i.match(toks("the cat sat on mat today")) == "one-edit"                # deletion
    assert i.match(toks("the cat sat on the big mat today")) == "one-edit"        # insertion
    assert i.match(toks("cat the sat on the mat today")) == "one-edit"            # adjacent transposition (docstring)
    assert i.match(toks("a c")) is None                                           # below 4 tokens: no one-edit
    long_a = "one two three four five six seven eight nine ten eleven twelve"
    assert idx(long_a).match(toks(long_a + " thirteen fourteen")) == "jaccard"     # 8 of 10 shingles shared
    assert idx(long_a).match(toks("one two three four five sun moon star sky cloud rain snow")) is None


def test_containment():
    source = " ".join(f"w{i}" for i in range(40))                              # one long source text
    caption = " ".join(f"w{i}" for i in range(10, 22))                         # 12 tokens inside it: Jaccard low, containment 1.0
    assert idx(source).match(toks(caption)) == "containment"
    assert idx(source).match(toks("w10 w11 w12 w13 w14")) is None              # 5 tokens: below the containment minimum
    partial = " ".join([f"w{i}" for i in range(10, 17)] + ["x1", "x2", "x3", "x4", "x5"])   # 3 of 8 shingles contained
    assert idx(source).match(toks(partial)) is None


def test_keyed_hash_matcher_sees_no_text():
    prot = F.NearIndex([F.keyed_tokens(F.text_key("secret sentence about the river bank").split(), SECRET)])
    m = F.Matcher(F.NearIndex(), prot, SECRET)
    assert m.match(F.text_key("Secret sentence about the river bank.")) == "protected-exact"
    assert m.match(F.text_key("secret sentence about the river shore")) == "protected-one-edit"
    assert F.Matcher(F.NearIndex(), prot, b"t" * 40).match(F.text_key("secret sentence about the river bank")) is None
    with pytest.raises(ValueError):
        F.Matcher(F.NearIndex(), prot, None)


def test_read_secret_refuses_repo_path_and_short(tmp_path):
    with pytest.raises(SystemExit):
        F.read_secret(ROOT / "README.md")
    short = tmp_path / "k"
    short.write_bytes(b"x" * 10)
    with pytest.raises(SystemExit):
        F.read_secret(short)


# ---- days, draw ----------------------------------------------------------------------------------------------------------------------

def test_day_split_is_by_day_and_near_the_share():
    days = [f"2022{m:02d}{d:02d}" for m in range(2, 13) for d in range(1, 29)]
    sides = {d: F.day_side(d) for d in days}
    share = sum(s == "test" for s in sides.values()) / len(days)
    assert 0.7 < share < 0.9
    rows = [dict(day=d, clip=f"{i}-{d}") for i, d in enumerate(days * 2)]
    split = F.split_days(rows)
    assert not {r["day"] for r in split["test"]} & {r["day"] for r in split["dev"]}
    assert F.day_side("20220301") == F.day_side("20220301", F.SALT_DAYS)


def test_draw_cap_order_refusals():
    r = [dict(clip=f"c{i}", video=f"v{i % 3}") for i in range(30)]
    d, st = F.draw(r, 6, 2, "salt")
    assert len(d) == 6 and st["refused_skipped"] == 0
    assert max(sum(1 for x in d if x["video"] == v) for v in ("v0", "v1", "v2")) == 2
    refused = frozenset({d[0]["clip"]})
    d2, st2 = F.draw(r, 6, 2, "salt", refused)
    assert d[0] not in d2 and len(d2) == 6 and st2 == dict(refused_skipped=1, refused_in_pool=1)
    assert F.choose_k(r, 6) == (2, False) and F.choose_k(r, 99, k_max=5) == (5, True)


def test_video_checks_dates_and_vacuous_youtube_check():
    out = F.video_checks([dict(video="2022.3.15", day="20220315"), dict(video="2023.1.1_d", day="20230101")], {"youtube-asl": set()})
    assert out["before_floor"] == 0 and out["youtube_id_check"].startswith("vacuous")
    with pytest.raises(SystemExit):
        F.video_checks([dict(video="2021.12.30", day="20211230")], {})


def test_complete_sentence_flag():
    assert F.complete_sentence("It is Tuesday, June 14.") and F.complete_sentence("\u201cWe will win!\u201d")
    assert not F.complete_sentence("by raging floodwaters that were powerful enough")
    marked, c = F.mark_complete([dict(clip="a", video="v", text="A one."), dict(clip="b", video="v", text="and so")])
    assert [r["complete_sentence"] for r in marked] == [True, False] and c["complete_sentence"] == 1


def test_guard_modes(tmp_path):
    g = F.GuardedStore(DirectoryStore(tmp_path))
    for key in (F.PROTECTED_SETS["c20"][0], F.PROTECTED_SETS["rater-draw"][0], f"{F.R20}/reserve.json",
                "acquisition/2026-10-17-v1/how2sign-public/how2sign_realigned_test.csv", f"{F.DM70}/unblurred_clips/test/x.mp4",
                "acquisition/2026-12-29-v1/dailymoth-70h-full/raw/unblurred_clips.tar.gz", f"{F.R20}/stacked-read/draws/draw201/control.json"):
        with pytest.raises(SystemExit):
            g.get(key)
    assert F.allowed_read(F.PROTECTED_SETS["c20"][0], "protect") and not F.allowed_read(F.TEXT_SOURCES["r10"][0][0], "protect")
    with pytest.raises(SystemExit):
        g.put(f"{F.R20}/elsewhere.json", b"x")
    g.put(f"{F.OUT_PREFIX}/inputs/a.json", b"x")
    g.put(f"{F.OUT_PREFIX}/inputs/a.json", b"x")
    with pytest.raises(SystemExit):
        g.put(f"{F.OUT_PREFIX}/inputs/a.json", b"y")


def test_real_pins():
    assert F.DM70_MANIFEST[1] == "3e5136e0a1c8712f69b7a3b9b1d8c4bb46bb75f7e2b38692205124e52a27608f"
    assert all(k.startswith(f"{F.DM70}/manifests/") for k in [*F.DM70_SPLIT_TSV.values(), *F.DM70_TRAIN_TSV.values()])


def test_pins_match_the_reads_that_used_them():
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
    got = {k: tuple(v) for k, v in {**F.PUBLIC_READ_SETS, **F.PROTECTED_SETS}.items()}
    assert got == {k: tuple(v) for k, v in want.items()}
    assert F.TEXT_SOURCES["r10"][0] == G.R10 and F.TEXT_SOURCES["r14b"][0] == G.R14B and F.TEXT_SOURCES["r19"][0] == M.R19
    assert F.TEXT_SOURCES["stem"][0] == M.STEM and F.TEXT_SOURCES["g4"][0] == S.G4_MANIFEST
    assert F.TEXT_SOURCES["flores-dev"][0] == S.FLORES_DEV and F.TEXT_SOURCES["flores-devtest"][0] == M.FLORES_DEVTEST
    assert F.TEXT_SOURCES["openasl"][0] == M.OPENASL and F.VIDEO_SOURCES["youtube-asl"] == M.YOUTUBE_ASL_IDS


# ---- end to end on a synthetic store -------------------------------------------------------------------------------------------------

def phrase(name):
    """A distinctive 7-token text for a source name."""
    h = hashlib.sha256(name.encode()).hexdigest()
    return "src " + " ".join(f"q{h[i:i + 4]}" for i in range(0, 24, 4))


class LoggingStore(DirectoryStore):
    def __init__(self, root):
        super().__init__(root)
        self.reads = []

    def get(self, key):
        self.reads.append(key)
        return super().get(key)


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.store = LoggingStore(tmp_path)
        self.mp = monkeypatch
        self.pins = {}

    def put(self, key, body: bytes):
        self.store.put(key, body)
        return (key, hashlib.sha256(body).hexdigest())


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    S = "syn"
    # public text sources
    fmt_body = {
        "json": lambda t: json.dumps({"records": [{"text": t}]}).encode(),
        "csv-sentence": lambda t: f"id,sentence\n1,{t}\n".encode(),
        "tsv-openasl": lambda t: f"vid\tyid\tstart\tend\traw-text\ttokenized-text\tgloss\tsplit\nv1\tAAAAAAAAAAA\t0\t1\t{t}\tx\tx\ttrain\n".encode(),
    }
    ts = {}
    for name, (_, fmt) in F.TEXT_SOURCES.items():
        ts[name] = (w.put(f"{S}/src/{name}", fmt_body[fmt](phrase(name))), fmt)
    monkeypatch.setattr(F, "TEXT_SOURCES", ts)
    monkeypatch.setattr(F, "PUBLIC_READ_SETS", {n: w.put(f"{S}/read/{n}.json", json.dumps({"records": [{"text": phrase(n)}]}).encode())
                                                for n in F.PUBLIC_READ_SETS})
    monkeypatch.setattr(F, "PROTECTED_SETS", {n: w.put(f"{S}/prot/{n}.json", json.dumps({"records": [{"text": phrase(n)}]}).encode())
                                              for n in F.PROTECTED_SETS})
    monkeypatch.setattr(F, "VIDEO_SOURCES", {"youtube-asl": w.put(f"{S}/ids.txt", b"AAAAAAAAAAA\n"),
                                             "youtube-sl-25": w.put(f"{S}/sl25.csv", b"AAAAAAAAAAA,ase\n"),
                                             "openasl": ts["openasl"][0], "r10": ts["r10"][0]})
    # DailyMoth: 60 days, 8 clips each, val/test alternating; injected captions on the first test-side days
    days = [(2022, m, d) for m in (3, 4, 5) for d in range(1, 21)]
    test_days = [x for x in days if F.day_side(f"{x[0]:04d}{x[1]:02d}{x[2]:02d}") == "test"]
    dev_days = [x for x in days if F.day_side(f"{x[0]:04d}{x[1]:02d}{x[2]:02d}") == "dev"]
    assert test_days and dev_days
    rows = {"val": [], "test": []}
    caption = {}
    n = 0
    for y, m, d in days:
        for i in range(8):
            n += 1
            clip = f"{n:07d}-{y}.{m}.{d}.mp4"
            caption[clip] = f"fresh caption {y} {m} {d} number {i}"
            rows["val" if i % 2 else "test"].append(clip)
    inject = (["flores-devtest", "r10", "uwb-translations", "openasl"] + list(F.PUBLIC_READ_SETS) + list(F.PROTECTED_SETS)
              + ["dm70-train", "dm70-srt-only"])
    test_side = [c for c in rows["test"] + rows["val"] if F.day_side(F.video_date(c.split("-", 1)[1][:-4])) == "test"]
    w.injected = {}
    for clip, name in zip(test_side, inject):
        caption[clip] = phrase(name) + " ."
        w.injected[name] = clip
    dev_side = [c for c in rows["test"] + rows["val"] if F.day_side(F.video_date(c.split("-", 1)[1][:-4])) == "dev"]
    w.dup_dev = dev_side[0]
    w.dup_test = test_side[len(inject)]
    caption[w.dup_dev] = caption[w.dup_test]                                  # a dev caption equal to a test-day caption
    split = {s: "".join(f"{c}\t2.0\t{caption[c]}\n" for c in rows[s]).encode() for s in rows}
    train = f"9000001-2021.5.5.mp4\t2.0\t{phrase('dm70-train')}\n".encode()
    manifest = b"video_name\tduration\tcaption\n" + train + split["val"] + split["test"]
    srt = ("video_name\tstart\tend\tcaption\n" + "".join(f"x\t0\t1\t{caption[c]}\n" for c in rows["val"] + rows["test"])
           + f"2021.5.5\t0\t1\t{phrase('dm70-train')}\n2021.5.6\t0\t1\t{phrase('dm70-srt-only')}\n").encode()
    tsv = {"val": split["val"], "test": split["test"], "train": train, "manifest": manifest, "srt_data": srt}
    keys = {s: f"{S}/dm70/{s}.tsv" for s in tsv}
    objects = [dict(key=keys[s], sha256=w.put(keys[s], b)[1]) for s, b in tsv.items()]
    monkeypatch.setattr(F, "DM70_SPLIT_TSV", {s: keys[s] for s in ("val", "test")})
    monkeypatch.setattr(F, "DM70_TRAIN_TSV", {s: keys[s] for s in ("train", "manifest", "srt_data")})
    monkeypatch.setattr(F, "DM70_MANIFEST", w.put(f"{S}/dm70/MANIFEST.json", json.dumps({"objects": objects}).encode()))
    # FLEURS: one devtest text equal to the FLORES devtest source (kept), one equal to G4's (g4_read), one fresh
    fl = [dict(example_id=f"devtest_document_0_sentence_{i}_signer_1", eng=t, signer=1, document_id="d0", video_name="v.mp4",
               start_time_sec=0, end_time_sec=5, fs_terms=[])
          for i, t in enumerate([phrase("flores-devtest"), phrase("g4"), "a fresh fleurs sentence here"])]
    monkeypatch.setattr(F, "FLEURS_META", w.put(f"{S}/fleurs.json", json.dumps(fl).encode()))
    monkeypatch.setattr(F, "N_TEST", 60)
    monkeypatch.setattr(F, "N_DEV", 20)
    # protect, then pin the copies
    bodies = F.protect(F.GuardedStore(w.store, "protect"), SECRET, upload=True, log=lambda *a, **k: None)
    monkeypatch.setattr(F, "PROTECTED_COPIES", {n: (f"{F.OUT_PREFIX}/protected/{n}.json", hashlib.sha256(b).hexdigest())
                                                for n, b in bodies.items()})
    w.caption = caption
    return w


def quiet(*a, **k):
    pass


def built(w, **kw):
    w.store.reads.clear()
    return {k: json.loads(v) for k, v in F.build(F.GuardedStore(w.store), SECRET, log=quiet, **kw).items()}


def test_end_to_end(world):
    w = world
    out = built(w)
    test, dev, fleurs = out["dm70-fresh-v1-test"], out["dm70-fresh-v1-dev"], out["fleurs-devtest-fresh-v1"]
    # protected sets: never read as text by build
    assert not set(w.store.reads) & {p[0] for p in F.PROTECTED_SETS.values()}
    # exactly N_TEST; day-disjoint; dev only from dev days
    assert test["sentences"] == F.N_TEST == len(test["records"])
    tdays, ddays = {r["day"] for r in test["records"]}, {r["day"] for r in dev["records"]}
    assert not tdays & ddays and not set(test["days"]) & set(dev["days"])
    assert all(F.day_side(r["day"]) == "dev" for r in dev["records"]) and all(F.day_side(r["day"]) == "test" for r in test["records"])
    # every injected source text (public, read sets, protected, DailyMoth train and srt-only, FLORES devtest) is excluded
    drawn = {r["clip"] for r in test["records"]} | {r["clip"] for r in dev["records"]}
    for name, clip in w.injected.items():
        assert clip not in drawn, name
    reasons = {k: v for k, v in test["counts"].items() if k.startswith("excluded_")}
    assert sum(reasons.values()) >= len(w.injected) and reasons.get("excluded_protected-exact") == len(F.PROTECTED_SETS)
    # the dev copy of a test-day caption is dropped from dev
    assert w.dup_dev not in drawn and dev["counts"].get("in_test_pool", 0) >= 1
    # flags
    assert test["development_only"] is False and dev["development_only"] is True
    assert test["seen_signer"] is True and dev["seen_signer"] is True and fleurs["seen_signer"] is False
    assert test["code_sha256"]["scripts/dm70_fresh_set.py"] == hashlib.sha256((ROOT / "scripts/dm70_fresh_set.py").read_bytes()).hexdigest()
    assert "code_commit" in test and test["per_video_cap"] >= 1 and test["k_fallback"] is False
    # FLEURS: FLORES devtest is not in its index (kept); G4's text is dropped
    assert {r["text"] for r in fleurs["records"]} == {phrase("flores-devtest"), "a fresh fleurs sentence here"}
    assert fleurs["counts"]["g4_read"] == 1 and fleurs["report_only"] is True
    assert set(F.PUBLIC_READ_SETS) <= set(test["exclusion_sources"]) and "dm70-train" in test["exclusion_sources"]


def test_refusals_are_replaced_in_order(world):
    first = built(world)["dm70-fresh-v1-test"]
    refused = frozenset(r["clip"] for r in first["records"][:5])
    second = built(world, refused=refused)["dm70-fresh-v1-test"]
    assert second["sentences"] == F.N_TEST and not refused & {r["clip"] for r in second["records"]}
    assert second["counts"]["refused_skipped"] == 5 and second["quality_filter"]["refused"] == 5
    assert second["per_video_cap"] == first["per_video_cap"]                       # k is fixed before the filter
    kept = [r["clip"] for r in first["records"][5:]]
    assert [c for c in (r["clip"] for r in second["records"]) if c in set(kept)] == kept   # survivors keep their order


def test_shortfall_fails(world, monkeypatch):
    monkeypatch.setattr(F, "N_TEST", 10_000)
    with pytest.raises(SystemExit, match="shortfall"):
        built(world)


def test_empty_source_fails(world, monkeypatch):
    name = "d20"
    monkeypatch.setitem(F.PUBLIC_READ_SETS, name, world.put("syn/read/empty.json", json.dumps({"records": []}).encode()))
    with pytest.raises(SystemExit, match="no text"):
        built(world)


def test_protected_copy_with_another_secret_fails(world):
    with pytest.raises(SystemExit, match="another secret"):
        F.build(F.GuardedStore(world.store), b"t" * 40, log=quiet)


def test_protected_text_refused_even_if_listed_among_public_pins(monkeypatch):
    monkeypatch.setitem(F.PUBLIC_READ_SETS, "c20-by-mistake", F.PROTECTED_SETS["c20"])
    assert not F.allowed_read(F.PROTECTED_SETS["c20"][0])
