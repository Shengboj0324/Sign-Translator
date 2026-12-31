"""Adversarial review of scripts/build_dm70_train_filtered.py (reports/dm70_train_filter_review.md).

A synthetic store laid out like R2: ``<MIRROR>/manifests.tar.gz`` (``dailymoth-70h/manifests/{train,val,test,manifest,srt_data}.tsv``),
``<MIRROR>/unblurred_clips.tar.gz`` (``dailymoth-70h/unblurred_clips/videos/00000/<clip>``) and ``<MIRROR>/raw_videos.tar.gz``
(``dailymoth-70h/raw_videos/<episode>.mp4``), the three pinned evaluation text sets under ``PINNED_EVAL_TEXT_KEYS`` and the two
keyed-hash protected copies. Every byte of an evaluation episode or day carries the marker ``EVALBYTES``.

``test_gap_*`` tests stated requirements the reviewed code did not meet (B1, B2, N1, N2, N3). They were ``xfail(strict=True)``; the
fix (branch dm70-train-filter-fix) meets them all and the markers are removed. The mutation runner (``tests/mutants_dm70_train_filter.py``)
deselects only tests still marked xfail (``-m "not xfail"``), so a mutant is killed only by a requirement the current code meets.

The builder now reads the caption drop list the local step (``scripts/dm70_train_caption_drops.py``) computes from this store with
the test secret; ``Mirror.run`` computes it fresh for each run, stores it at the private key ``dailymoth.CAPTION_DROPS_KEY`` and
pins its SHA-256, as the real (private, never committed) list is on R2. Every caption and clip here is synthetic. The synthetic week-level exclusion drops ``0000012-2022.6.13.mp4`` (the Monday before the evaluation day 2022.6.14).
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402

QUIET = dict(log=lambda *a, **k: None)
EVAL_EPS = frozenset({"2022.6.14", "2023.4.24_d"})
MARK = b"EVALBYTES"
SECRET = b"s" * 40                                     # a test secret (the real one never enters a test)

# clip -> (seconds, caption). Episodes 2022.6.14 (val) and 2023.4.24_d (test) are evaluation episodes; 2023.4.24 is the same day.
TRAIN = {
    "0000001-2021.1.4_political.mp4": (3.0, "The president spoke about the economy on Monday"),
    "0000002-2021.1.4_top.mp4": (2.0, "Here are the top stories of the day"),
    "0000003-2022.6.14.mp4": (4.0, "an evaluation-episode train clip"),
    "0000004-2023.4.24.mp4": (5.0, "a same-day sibling of an evaluation episode"),
    "0000005-2022.7.1.mp4": (6.0, "Snow is expected in Denver later this week"),
    # synthetic caption leaks from episodes that are themselves allowed (one per kind of test; nothing here mirrors real hits)
    "0000008-2021.3.2.mp4": (2.5, "All entrances to Yellowstone were closed today"),         # exact = a fresh test text
    "0000009-2021.3.3.mp4": (2.5, "the governor signed the new voting law"),                 # 7 tokens inside a test text
    "0000010-2021.3.4.mp4": (2.5, "thank you so much everyone"),                              # one edit from a protected text   
    "0000012-2022.6.13.mp4": (3.5, "the Monday broadcast before an evaluation day"),        # same ISO week as 2022.6.14: week-excluded
}
VAL = {"0000006-2022.6.14.mp4": (1.0, "val caption")}
TEST = {"0000007-2023.4.24_d.mp4": (1.5, "test caption")}
EVAL_TEXTS = {
    "dm70-fresh-v1-test": ["All entrances to Yellowstone were closed today",
                           "On Tuesday the governor signed the new voting law into effect after a long fight"],
    "dm70-fresh-v1-dev": ["The storm moved east overnight"],
    "fleurs-devtest-fresh-v1": ["Wikinews reported the launch of the satellite"],
}
PROTECTED_TEXT = {"c20": ["thank you so much everybody"], "rater-draw": ["the dog runs to the park", "thank you very much everyone"]}
KEPT = ["0000001-2021.1.4_political.mp4", "0000002-2021.1.4_top.mp4", "0000005-2022.7.1.mp4", "0000008-2021.3.2.mp4",
        "0000009-2021.3.3.mp4", "0000010-2021.3.4.mp4"]
KEPT_EPS = sorted(D.episode_of(c) for c in KEPT)
#: dropped by the caption check (exact; caption inside a test text; one edit from a protected text), with their SRT rows
CAPTION_DROPPED = ["0000008-2021.3.2.mp4", "0000009-2021.3.3.mp4", "0000010-2021.3.4.mp4"]
WRITTEN = sorted(set(KEPT) - set(CAPTION_DROPPED))
WEEK_EXCLUDED = ("2022.6.13",)
KEPT_DAYS_BEFORE = (2022, 7, 2)
ALL_EPS = sorted({D.episode_of(c) for c in (*TRAIN, *VAL, *TEST)})


def blocked(ep: str) -> bool:
    return D.blocked_episode(ep, EVAL_EPS)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def clip_bytes(name: str) -> bytes:
    return (MARK if blocked(D.episode_of(name)) else b"OK") + b"|clip|" + name.encode()


def raw_bytes(ep: str) -> bytes:
    return (MARK if blocked(ep) else b"OK") + b"|raw|" + ep.encode()


def tar_gz(members: dict, symlinks: dict | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        for name, target in (symlinks or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            t.addfile(info)
    return buf.getvalue()


def split_tsv(rows: dict) -> bytes:
    return "".join(f"{c}\t{s}\t{t}\n" for c, (s, t) in rows.items()).encode()


def clip_member(name: str) -> str:
    return f"dailymoth-70h/unblurred_clips/videos/00000/{name}"


class Mirror:
    def __init__(self, tmp_path, monkeypatch):
        import build_dm70_train_filtered as B
        import dm70_fresh_set as F
        from signtranslator.data.text_motion_dataset import DirectoryStore
        import dm70_train_caption_drops as P
        self.B, self.F, self.P, self.store, self.root, self.mp = B, F, P, DirectoryStore(tmp_path), tmp_path, monkeypatch
        monkeypatch.setattr(D, "eval_set", lambda: EVAL_EPS)
        monkeypatch.setattr(D, "WEEK_EXCLUDED_EPISODES", WEEK_EXCLUDED)
        monkeypatch.setattr(D, "KEPT_DAYS_BEFORE", KEPT_DAYS_BEFORE)
        self.freeze_mirror_manifest = False
        self.extra_manifest_members: dict = {}
        self.workdir = tmp_path.parent / f"{tmp_path.name}-work"          # local archive copies (outside the store)
        self.train, self.val, self.test = dict(TRAIN), dict(VAL), dict(TEST)
        self.clips = {clip_member(c): clip_bytes(c) for c in (*self.train, *self.val, *self.test)}
        self.raws = {f"dailymoth-70h/raw_videos/{e}.mp4": raw_bytes(e) for e in ALL_EPS}
        self.clip_links: dict = {}
        # pinned evaluation text sets (the fresh sets' JSON format) and their SHA-256 pins
        pins = {}
        for n, texts in EVAL_TEXTS.items():
            body = json.dumps(dict(kind="dm70-fresh-set", records=[dict(clip=f"c{i}", text=t) for i, t in enumerate(texts)])).encode()
            self.store.put(D.PINNED_EVAL_TEXT_KEYS[n], body)
            pins[n] = hashlib.sha256(body).hexdigest()
        monkeypatch.setattr(D, "PINNED_EVAL_TEXT_SETS", pins)
        # keyed-hash protected copies, as dm70_fresh_set.protect writes them
        sets, copies = {}, {}
        for n, texts in PROTECTED_TEXT.items():
            src_sha = hashlib.sha256(n.encode()).hexdigest()
            hashed = sorted(list(F.keyed_tokens(F.text_key(t).split(), SECRET)) for t in texts)
            body = json.dumps(dict(kind="protected-keyed-tokens", set=n, source_sha256=src_sha, key_id=F.key_id(SECRET),
                                   texts=hashed), sort_keys=True).encode()
            key = f"{F.OUT_PREFIX}/protected/{n}.json"
            self.store.put(key, body)
            sets[n], copies[n] = (f"{F.R20}/{n}-never-read.json", src_sha), (key, hashlib.sha256(body).hexdigest())
        monkeypatch.setattr(F, "PROTECTED_SETS", sets)
        monkeypatch.setattr(F, "PROTECTED_COPIES", copies)
        self.secret_file = tmp_path.parent / f"{tmp_path.name}-secret"
        self.secret_file.write_bytes(SECRET)

    def write(self):
        m = "dailymoth-70h/manifests/"
        every = {**self.train, **self.val, **self.test}
        manifest = "video_name\tduration\tcaption\n" + split_tsv(every).decode()
        srt = "video_name\tstart\tend\tcaption\n" + "".join(f"{D.episode_of(c)}\t00:00:00,000\t00:00:0{int(s)},000\t{t}\n"
                                                             for c, (s, t) in every.items())
        self.store.put(f"{self.B.MIRROR}/manifests.tar.gz", tar_gz({
            m + "srt_data.tsv": srt.encode(), m + "train.tsv": split_tsv(self.train), m + "test.tsv": split_tsv(self.test),
            m + "val.tsv": split_tsv(self.val), m + "manifest.tsv": manifest.encode(), **self.extra_manifest_members}))
        self.store.put(f"{self.B.MIRROR}/unblurred_clips.tar.gz", tar_gz(self.clips, self.clip_links))
        self.store.put(f"{self.B.MIRROR}/raw_videos.tar.gz", tar_gz(self.raws))
        if not self.freeze_mirror_manifest:          # the mirror MANIFEST.json lists each archive's SHA-256; its own SHA is pinned
            body = json.dumps(dict(objects=[dict(key=f"{self.B.MIRROR}/{a}", sha256=sha(self.store.get(f"{self.B.MIRROR}/{a}")),
                                                 bytes=len(self.store.get(f"{self.B.MIRROR}/{a}"))) for a in self.B.ARCHIVES])).encode()
            self.store.put(self.B.MIRROR_MANIFEST[0], body)
            self.mp.setattr(self.B, "MIRROR_MANIFEST", (self.B.MIRROR_MANIFEST[0], sha(body)))
        return self

    def drops(self) -> bytes:
        """The local caption step on this store (the secret read by path, as on the Mac)."""
        return self.P.plan(self.store, self.F.read_secret(self.secret_file), log=QUIET["log"])

    def run(self, **kw):
        args = dict(QUIET, expected=dict(train_clips_kept=len(KEPT)), expected_raw=len(KEPT_EPS),
                    expected_drops=dict(clips=len(CAPTION_DROPPED), srt_rows=len(CAPTION_DROPPED)),
                    expected_written=dict(clips=len(WRITTEN), hours=round(sum(TRAIN[c][0] for c in WRITTEN) / 3600, 2),
                                          srt_rows=len(WRITTEN)))
        if "drops" not in kw:                         # the private list on the store, fetched by the build by its pinned SHA-256
            body = self.drops()
            if self.store.exists(D.CAPTION_DROPS_KEY):
                (self.root / D.CAPTION_DROPS_KEY).unlink()
            self.store.put(D.CAPTION_DROPS_KEY, body)
            self.mp.setattr(D, "CAPTION_DROPS_SHA256", sha(body))      # what the commit pins for the real list
        assert "secret_file" not in inspect.signature(self.B.run).parameters      # the pod build never takes the secret
        args.update(workdir=self.workdir, sleep=lambda s: None)
        args.update(kw)
        return self.B.run(self.store, **args)

    def out(self) -> list[str]:
        return self.store.list(self.B.OUT + "/")

    def rows(self, name: str) -> list[list[str]]:
        text = self.store.get(f"{self.B.OUT}/manifests/{name}").decode()
        return [line.split("\t") for line in text.splitlines()[(1 if name.startswith("srt") else 0):] if line.strip()]


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    return Mirror(tmp_path, monkeypatch)


# ---- episode exclusion: what the current code guarantees ---------------------------------------------------------------------------

def test_no_evaluation_byte_reaches_the_prefix(mirror):
    assert mirror.write().run() == 0
    keys = mirror.out()
    assert all(MARK not in mirror.store.get(k) for k in keys)
    clips = sorted(k.rsplit("/", 1)[-1] for k in keys if "/clips/" in k)
    raws = sorted(k.rsplit("/", 1)[-1] for k in keys if "/raw_videos/" in k)
    assert clips == WRITTEN and raws == sorted(f"{e}.mp4" for e in KEPT_EPS)
    D.assert_names_training_safe([k.split(mirror.B.OUT + "/", 1)[1] for k in keys if "/clips/" in k or "/raw_videos/" in k],
                                 EVAL_EPS)
    for k in keys:                                           # every stored clip/raw is byte-identical to its archive member
        name = k.rsplit("/", 1)[-1]
        if "/clips/" in k:
            assert mirror.store.get(k) == mirror.clips[clip_member(name)]
        elif "/raw_videos/" in k:
            assert mirror.store.get(k) == mirror.raws[f"dailymoth-70h/raw_videos/{name}"]


def test_manifest_rows_hold_only_allowed_clips_and_episodes(mirror):
    assert mirror.write().run() == 0
    train = mirror.rows("train_allowed.tsv")
    assert sorted(r[0] for r in train) == WRITTEN
    D.assert_names_training_safe([r[0] for r in train], EVAL_EPS)
    srt = mirror.rows("srt_allowed.tsv")
    assert sorted({r[0] for r in srt}) == sorted(D.episode_of(c) for c in WRITTEN) and not any(blocked(r[0]) for r in srt)
    header = mirror.store.get(f"{mirror.B.OUT}/manifests/srt_allowed.tsv").decode().splitlines()[0]
    assert header == "video_name\tstart\tend\tcaption"


def test_manifest_lists_every_object_with_its_sha256_and_is_written_last(mirror):
    assert mirror.write().run() == 0
    man = json.loads(mirror.store.get(f"{mirror.B.OUT}/MANIFEST.json"))
    listed = {o["key"]: o for o in [*man["objects"], *man["manifests"]]}
    listed[man["licence_key"]] = None
    assert set(listed) == set(mirror.out()) - {f"{mirror.B.OUT}/MANIFEST.json"}
    for key, o in listed.items():
        if o is not None:
            data = mirror.store.get(key)
            assert o["sha256"] == hashlib.sha256(data).hexdigest() and o["bytes"] == len(data)
    assert man["summary"]["train_clips_kept"] == len(KEPT) and man["raw_videos_kept"] == len(KEPT_EPS)
    assert man["raw_videos_refused"] == len(ALL_EPS) - len(KEPT_EPS)
    cc = man["caption_check"]
    assert cc["status"] == "applied" and cc["drop_list_sha256"] == D.CAPTION_DROPS_SHA256
    assert cc["drop_list"] == D.CAPTION_DROPS_KEY
    assert cc["dropped"] == dict(clips=len(CAPTION_DROPPED), srt_rows=len(CAPTION_DROPPED))       # counts only, never the names
    assert not any(c in json.dumps(cc) for c in CAPTION_DROPPED)
    assert man["week_exclusion"]["episodes"] == list(WEEK_EXCLUDED) and man["week_exclusion"]["clips"] == 1
    assert man["schema"] == D.FILTERED_SCHEMA and set(man["source_archives"]) == set(mirror.B.ARCHIVES)
    assert {k: v["sha256"] for k, v in man["source_archives"].items()} == {
        a: sha(mirror.store.get(f"{mirror.B.MIRROR}/{a}")) for a in mirror.B.ARCHIVES}
    assert man["code_commit"] and set(man["code_sha256"]) >= {"scripts/build_dm70_train_filtered.py", "signtranslator/data/dailymoth.py"}
    assert man["rows"] == dict(train_allowed=len(WRITTEN), srt_allowed=len(WRITTEN))
    D.check_filtered_manifest(mirror.store.get(f"{mirror.B.OUT}/MANIFEST.json"))      # what every training loader checks


def test_same_day_sibling_and_suffix_variants_are_excluded(mirror):
    mirror.train["0000011-2022.6.14_political.mp4"] = (2.0, "a suffixed sibling of an evaluation day")
    mirror.clips[clip_member("0000011-2022.6.14_political.mp4")] = clip_bytes("0000011-2022.6.14_political.mp4")
    mirror.raws["dailymoth-70h/raw_videos/2022.6.14_political.mp4"] = raw_bytes("2022.6.14_political")
    assert mirror.write().run() == 0
    assert not any("2022.6.14" in k or "2023.4.24" in k for k in mirror.out())


def test_count_mismatch_or_foreign_eval_set_writes_nothing(mirror):
    mirror.write()
    with pytest.raises(SystemExit):
        mirror.run(expected=dict(train_clips_kept=len(KEPT) + 1))
    assert mirror.out() == []
    mirror.val["0000012-2022.8.1.mp4"] = (1.0, "a val clip of an episode outside the frozen set")
    mirror.write()
    with pytest.raises(SystemExit, match="differ from data/dailymoth_eval_episodes.json"):
        mirror.run()
    assert mirror.out() == []


@pytest.mark.parametrize("member", ["../0000001-2021.1.4_political.mp4", "/abs/0000001-2021.1.4_political.mp4",
                                    "dailymoth-70h/../../0000001-2021.1.4_political.mp4"])
def test_unsafe_member_names_stop_the_build(mirror, member):
    mirror.clips = {member: b"OK", **mirror.clips}
    mirror.write()
    with pytest.raises(SystemExit, match="unsafe"):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


def test_a_symlinked_allowed_name_is_not_followed(mirror):
    name = "0000005-2022.7.1.mp4"
    del mirror.clips[clip_member(name)]
    mirror.clip_links = {clip_member(name): clip_member("0000006-2022.6.14.mp4")}
    assert mirror.write().run() == 1
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")
    assert all(MARK not in mirror.store.get(k) for k in mirror.out())


@pytest.mark.parametrize("data", [b"OK|other bytes", None])
def test_a_duplicate_member_stops_the_build(mirror, data):
    """N5: any repeated clip basename is refused, with other bytes or the same ones."""
    name = "0000001-2021.1.4_political.mp4"
    mirror.clips[f"dailymoth-70h/unblurred_clips/videos/99999/{name}"] = data or mirror.clips[clip_member(name)]
    mirror.write()
    with pytest.raises(SystemExit, match="duplicate clip"):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


@pytest.mark.parametrize("member", ["dailymoth-70h/raw_videos/2021.1.4_top.mp4", "dailymoth-70h/raw_videos/2021.1.4_top.mkv",
                                    "dailymoth-70h/raw_videos/2022.6.14.mov"])
def test_a_duplicate_raw_episode_stops_the_build(mirror, member):
    """N5: a second raw video of an episode (any extension, allowed or evaluation) is refused."""
    raws = dict(mirror.raws)
    mirror.raws = {**raws, f"other/{member}": b"OK|second copy"} if member in raws else {**raws, member: b"OK|second copy"}
    mirror.write()
    with pytest.raises(SystemExit, match="duplicate raw video"):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


def test_raw_video_shortfall_or_unparseable_member_stops_before_the_manifest(mirror):
    del mirror.raws["dailymoth-70h/raw_videos/2022.7.1.mp4"]
    assert mirror.write().run() == 1
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


def test_unparseable_raw_member_fails_closed(mirror):
    mirror.raws["dailymoth-70h/raw_videos/._2021.1.4_top.mp4"] = b"OK|appledouble"
    mirror.write()
    with pytest.raises(ValueError):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


# ---- write-once, resumability, idempotence ----------------------------------------------------------------------------------------

def test_write_once_conflict_stops_the_build(mirror):
    mirror.write()
    mirror.store.put(f"{mirror.B.OUT}/clips/0000002-2021.1.4_top.mp4", b"OK|something else")
    with pytest.raises(SystemExit, match="write-once"):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


def test_an_interrupted_run_resumes_to_the_same_objects(mirror, monkeypatch):
    mirror.write()
    real, calls = mirror.B.write_once, []

    def dies_after_three(store, key, payload):
        calls.append(key)
        if len(calls) > 3:
            raise ConnectionError("stream reset")
        return real(store, key, payload)
    monkeypatch.setattr(mirror.B, "write_once", dies_after_three)
    with pytest.raises(ConnectionError):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json") and len(mirror.out()) == 3
    monkeypatch.setattr(mirror.B, "write_once", real)
    assert mirror.run() == 0
    first = {k: mirror.store.get(k) for k in mirror.out()}
    assert mirror.run() == 0                                             # MANIFEST present: nothing to do
    (mirror.root / mirror.B.OUT / "MANIFEST.json").unlink()
    assert mirror.run() == 0                                             # rebuilt from the stored objects
    second = {k: mirror.store.get(k) for k in mirror.out()}
    assert set(first) == set(second)
    strip = lambda b: {k: v for k, v in json.loads(b).items() if k != "generated_utc"}   # noqa: E731
    for k in first:
        assert (strip(first[k]) == strip(second[k])) if k.endswith("MANIFEST.json") else first[k] == second[k]


# ---- known gaps (blocking and non-blocking): strict xfail until fixed --------------------------------------------------------------

def _caption_index():
    import dm70_fresh_set as F
    return F, F.NearIndex(tuple(F.text_key(t).split()) for v in EVAL_TEXTS.values() for t in v)


def test_gap_no_caption_equal_or_near_a_pinned_eval_text_is_written(mirror):
    F, idx = _caption_index()
    try:
        code = mirror.write().run()
    except (SystemExit, ValueError):                            # refusing the whole build is acceptable only before any write
        assert mirror.out() == []
        return
    assert code == 0
    caps = [r[-1] for r in mirror.rows("train_allowed.tsv")] + [r[-1] for r in mirror.rows("srt_allowed.tsv")]
    hits = [c for c in caps if idx.match(tuple(F.text_key(c).split())) in ("exact", "one-edit", "jaccard")]
    assert hits == []


def test_gap_a_train_caption_contained_in_an_eval_text_is_dropped(mirror):
    F, _ = _caption_index()
    assert mirror.write().run() == 0
    evals = [F.shingles(tuple(F.text_key(t).split())) for v in EVAL_TEXTS.values() for t in v]
    contained = []
    for c in [r[-1] for r in mirror.rows("train_allowed.tsv")]:        # >= 0.8 of the caption's 5-grams inside one eval text
        t = tuple(F.text_key(c).split())
        s = F.shingles(t)
        if len(t) >= F.CONTAIN_MIN_TOKENS and s and any(len(s & g) / len(s) >= F.CONTAIN for g in evals):
            contained.append(c)
    assert contained == []


def test_gap_caption_leak_check_catches_an_eval_text_inside_a_longer_train_caption():
    ev = json.dumps(dict(records=[dict(text="the governor signed the new voting law")])).encode()
    pinned = {"set": hashlib.sha256(ev).hexdigest()}
    with pytest.raises(ValueError):
        D.caption_leak_check(["On Tuesday the governor signed the new voting law into effect after a long fight"], {"set": ev},
                             pinned=pinned)


def test_gap_a_caption_near_a_protected_text_is_dropped(mirror):
    F = mirror.F
    idx, _ = F.protected_index(F.GuardedStore(mirror.store), SECRET)
    code = mirror.write().run()
    assert code == 0
    caps = [r[-1] for r in mirror.rows("train_allowed.tsv")] + [r[-1] for r in mirror.rows("srt_allowed.tsv")]
    assert [c for c in caps if idx.match(F.keyed_tokens(tuple(F.text_key(c).split()), SECRET))] == []


@pytest.mark.parametrize("archive", ["unblurred_clips", "raw_videos", "manifests"])
def test_gap_a_tampered_archive_is_refused(mirror, archive):
    """N1: the mirror MANIFEST.json (pinned) lists each archive's SHA-256; a changed byte under the same name is refused and
    MANIFEST.json is not written. (The fix's fixture writes the mirror MANIFEST.json; it is frozen before the tampering.)"""
    mirror.write()
    drops = mirror.drops()                                # the caption step saw the untampered manifests
    mirror.freeze_mirror_manifest = True
    if archive == "unblurred_clips":
        mirror.clips[clip_member("0000001-2021.1.4_political.mp4")] = b"OK|tampered"
    elif archive == "raw_videos":
        mirror.raws["dailymoth-70h/raw_videos/2021.1.4_top.mp4"] = b"OK|tampered"
    else:
        mirror.train["0000001-2021.1.4_political.mp4"] = (3.0, "The president spoke about the economy on Tuesday")
    mirror.write()
    with pytest.raises(SystemExit, match="SHA-256"):
        mirror.run(drops=drops, drops_sha256=sha(drops))
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")


def test_an_unpinned_mirror_manifest_is_refused(mirror):
    mirror.write()
    pin = mirror.B.MIRROR_MANIFEST
    mirror.store.put(pin[0], mirror.store.get(pin[0]) + b" ")
    with pytest.raises(SystemExit, match="pinned mirror MANIFEST"):
        mirror.run()
    assert mirror.out() == []


@pytest.mark.parametrize("key", [
    D.FILTERED_PREFIX + "../dailymoth-70h-full/raw/raw_videos.tar.gz",
    "./" + D.MIRROR_PREFIXES[0] + "raw/raw_videos.tar.gz",
    D.MIRROR_PREFIXES[0].replace("/dailymoth", "//dailymoth") + "raw/raw_videos.tar.gz"])
def test_gap_guarded_fetch_normalises_keys(tmp_path, key):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    store.put(D.MIRROR_PREFIXES[0] + "raw/raw_videos.tar.gz", MARK)
    store.put(D.FILTERED_PREFIX + "manifests/train_allowed.tsv", b"")       # the filtered prefix exists once built
    assert store.get(key) == MARK                              # the odd key resolves to the mirror object on a directory store
    with pytest.raises((PermissionError, ValueError)):
        D.guarded_fetch(store.get)(key)


@pytest.mark.parametrize("name", ["0000011-2022.06.14.mp4", "dailymoth-70h/raw_videos/2022.06.14_extra.mp4", "2022.06.14@0-1000"])
def test_gap_zero_padded_dates_are_blocked(name):
    with pytest.raises(ValueError):
        D.assert_names_training_safe([name], EVAL_EPS)


# ---- the fix: caption drop list, week-level exclusion, date invariant, read-side refusal ------------------------------------------

def test_the_drop_list_holds_names_and_ids_only_and_is_deterministic(mirror):
    mirror.write()
    body = mirror.drops()
    assert body == mirror.drops()                                        # same inputs, same bytes (the SHA-256 is pinned)
    doc = json.loads(body)
    assert [d["clip"] for d in doc["clips"]] == CAPTION_DROPPED
    assert sorted(d["id"].split("\t")[0] for d in doc["srt_rows"]) == sorted(D.episode_of(c) for c in CAPTION_DROPPED)
    reasons = {d["clip"]: d["reason"] for d in doc["clips"]}
    assert reasons["0000008-2021.3.2.mp4"] == "dm70-fresh-v1-test:exact"
    assert reasons["0000009-2021.3.3.mp4"] == "dm70-fresh-v1-test:containment"
    assert reasons["0000010-2021.3.4.mp4"] == "protected:one-edit"           # the protected set is not named (rule section 4)
    text = body.decode().lower()
    for caption in [t for _, t in TRAIN.values()] + [t for v in EVAL_TEXTS.values() for t in v] + [t for v in PROTECTED_TEXT.values()
                                                                                                    for t in v]:
        assert caption.lower() not in text                               # no caption, no evaluation text
    assert SECRET.decode() not in body.decode()


def test_an_eval_text_inside_a_longer_caption_is_dropped_both_ways(mirror):
    """Containment in the reverse direction: a short evaluation text sitting inside a longer kept train caption."""
    mirror.train["0000013-2021.3.5.mp4"] = (4.0, "Officials said the storm moved east overnight and then weakened over the sea")
    EVAL_TEXTS_ = {**EVAL_TEXTS, "dm70-fresh-v1-dev": ["the storm moved east overnight and then weakened"]}
    pins = {}
    for n, texts in EVAL_TEXTS_.items():
        body = json.dumps(dict(kind="dm70-fresh-set", records=[dict(clip=f"c{i}", text=t) for i, t in enumerate(texts)])).encode()
        mirror.store.put(D.PINNED_EVAL_TEXT_KEYS[n], body)
        pins[n] = sha(body)
    mirror.mp.setattr(D, "PINNED_EVAL_TEXT_SETS", pins)
    mirror.clips[clip_member("0000013-2021.3.5.mp4")] = clip_bytes("0000013-2021.3.5.mp4")
    mirror.raws["dailymoth-70h/raw_videos/2021.3.5.mp4"] = raw_bytes("2021.3.5")
    mirror.write()
    doc = json.loads(mirror.drops())
    assert {d["clip"]: d["reason"] for d in doc["clips"]}["0000013-2021.3.5.mp4"] == "dm70-fresh-v1-dev:containment-reverse"
    assert mirror.run(expected=dict(train_clips_kept=len(KEPT) + 1), expected_raw=len(KEPT_EPS) + 1,
                      expected_drops=dict(clips=4, srt_rows=4)) == 0
    assert not mirror.store.exists(f"{mirror.B.OUT}/clips/0000013-2021.3.5.mp4")
    assert "2021.3.5" not in mirror.store.get(f"{mirror.B.OUT}/manifests/srt_allowed.tsv").decode()


@pytest.mark.parametrize("break_it", ["sha", "manifests", "rows", "count", "foreign_clip", "foreign_srt", "eval_sets"])
def test_a_drop_list_that_does_not_fit_this_build_writes_nothing(mirror, break_it):
    mirror.write()
    body = mirror.drops()
    doc = json.loads(body)
    kw = {}
    if break_it == "sha":
        kw = dict(drops=body, drops_sha256=sha(body + b" "))
    elif break_it == "count":
        kw = dict(drops=body, drops_sha256=sha(body), expected_drops=dict(clips=2, srt_rows=2))
    else:
        if break_it == "manifests":
            doc["manifests_sha256"] = "0" * 64
        elif break_it == "rows":
            doc["checked"]["train_rows"] -= 1
        elif break_it == "foreign_clip":                              # counts made to fit: only the membership check stops it
            doc["clips"].append(dict(clip="0000003-2022.6.14.mp4", reason="x"))
            kw = dict(expected_drops=dict(clips=4, srt_rows=3))
        elif break_it == "foreign_srt":
            doc["srt_rows"].append(dict(id="2021.1.4_top\t00:00:09,000\t00:00:10,000", reason="x"))
            kw = dict(expected_drops=dict(clips=3, srt_rows=4))
        else:
            doc["eval_sets"]["dm70-fresh-v1-test"] = "0" * 64
        b = json.dumps(doc).encode()
        kw.update(drops=b, drops_sha256=sha(b))
    with pytest.raises(SystemExit):
        mirror.run(**kw)
    assert mirror.out() == []


def test_the_drop_list_is_private_and_pinned():
    """The list names clips whose captions match protected or fresh-test texts, so it is never in the (public) repository: the
    repository pins its SHA-256 and counts; training reads refuse its key. DM70_CAPTION_DROPS (a path to the private copy) checks it."""
    import os
    import build_dm70_train_filtered as B
    assert len(D.CAPTION_DROPS_SHA256) == 64 and D.CAPTION_DROPS_SHA256 != "PENDING"
    assert "private" in D.CAPTION_DROPS_KEY and not D.CAPTION_DROPS_KEY.startswith(D.FILTERED_PREFIX)
    with pytest.raises(PermissionError):
        D.guarded_fetch(lambda key: b"")(D.CAPTION_DROPS_KEY)
    assert not list((ROOT / "data").glob("*caption_drop*"))
    assert B.EXPECTED_WRITTEN["clips"] == D.EXPECTED["train_clips_kept"] - B.EXPECTED_CAPTION_DROPS["clips"]
    path = os.environ.get("DM70_CAPTION_DROPS")
    if not path:
        pytest.skip("DM70_CAPTION_DROPS not set (the private copy)")
    raw = Path(path).read_bytes()
    assert sha(raw) == D.CAPTION_DROPS_SHA256
    doc = json.loads(raw)
    assert dict(clips=len(doc["clips"]), srt_rows=len(doc["srt_rows"])) == B.EXPECTED_CAPTION_DROPS
    assert doc["eval_sets"] == D.PINNED_EVAL_TEXT_SETS and doc["week_excluded_episodes"] == list(D.WEEK_EXCLUDED_EPISODES)
    assert doc["mirror_manifest_sha256"] == B.MIRROR_MANIFEST[1] and doc["eval_episodes_sha256"] == D.EVAL_EPISODES_SHA256


def test_the_drop_list_is_never_written_inside_the_repository(tmp_path):
    import dm70_train_caption_drops as P
    inside = ROOT / "data" / "x-drop-list-probe.json"
    try:
        with pytest.raises(SystemExit, match="private"):
            P.write_private(b"{}", inside)
    finally:
        inside.unlink(missing_ok=True)                    # a broken guard (mutant M70) must not leave the file in the repository
    out = P.write_private(b"{}", tmp_path / "private" / "drops.json")
    assert out.read_bytes() == b"{}" and oct(out.stat().st_mode & 0o777) == "0o600"


def test_the_week_level_exclusion_is_declared_and_checked(mirror):
    assert mirror.write().run() == 0
    assert not any("2022.6.13" in k for k in mirror.out())
    assert D.blocked_episode("2022.6.13", EVAL_EPS) and D.blocked_episode("2022.6.19_x", EVAL_EPS)       # Monday and Sunday of W24
    assert not D.blocked_episode("2022.6.12", EVAL_EPS) and not D.blocked_episode("2022.6.20", EVAL_EPS)


def test_an_undeclared_week_exclusion_writes_nothing(mirror, monkeypatch):
    mirror.write()
    monkeypatch.setattr(D, "WEEK_EXCLUDED_EPISODES", ())
    with pytest.raises(SystemExit, match="week-level exclusion"):
        mirror.run()
    assert mirror.out() == []


def test_a_kept_day_on_or_after_the_boundary_writes_nothing(mirror, monkeypatch):
    mirror.write()
    monkeypatch.setattr(D, "KEPT_DAYS_BEFORE", (2022, 7, 1))
    with pytest.raises(SystemExit, match="on or after"):
        mirror.run()
    assert mirror.out() == []


def test_real_week_exclusion_drops_2022_1_31_only_before_the_first_eval_day():
    eps = D.eval_set()
    assert min(D.day_key(e) for e in eps) == (2022, 2, 1)
    assert D.blocked_episode("2022.1.31") and not D.blocked_episode("2022.1.30") and not D.blocked_episode("2022.1.28")
    assert D.WEEK_EXCLUDED_EPISODES == ("2022.1.31",) and D.KEPT_DAYS_BEFORE == (2022, 1, 31)


@pytest.mark.parametrize("manifest", [None, "schema", "caption_check", "drop_sha", "week", "eval_sha"])
def test_training_reads_of_the_prefix_need_the_recorded_caption_check(mirror, manifest):
    assert mirror.write().run() == 0
    key = f"{mirror.B.OUT}/MANIFEST.json"
    good = json.loads(mirror.store.get(key))
    fetch = D.guarded_fetch(mirror.store.get)
    assert fetch(f"{D.FILTERED_PREFIX}manifests/train_allowed.tsv") and fetch.filtered_checked
    if manifest is None:
        (mirror.root / key).unlink()
    else:
        bad = json.loads(json.dumps(good))
        if manifest == "schema":
            bad["schema"] = "dailymoth-train-filtered-1"
        elif manifest == "caption_check":
            del bad["caption_check"]
        elif manifest == "drop_sha":
            bad["caption_check"]["drop_list_sha256"] = "0" * 64
        elif manifest == "week":
            bad["week_exclusion"]["episodes"] = []
        else:
            bad["eval_episodes_sha256"] = "0" * 64
        mirror.store.put(key, json.dumps(bad).encode())
    fresh = D.guarded_fetch(mirror.store.get)
    for k in (f"{D.FILTERED_PREFIX}manifests/train_allowed.tsv", f"{D.FILTERED_PREFIX}clips/{WRITTEN[0]}",
              f"./{D.FILTERED_PREFIX}clips/{WRITTEN[0]}"):
        with pytest.raises((PermissionError, FileNotFoundError)):
            fresh(k)
    assert not fresh.filtered_checked


def test_the_pod_build_reads_no_evaluation_text_and_no_secret(mirror, monkeypatch):
    """B1 split: the build's reads are the mirror (MANIFEST.json and its three archives) and its own prefix; never a pinned evaluation
    set or a protected copy."""
    mirror.write()
    body = mirror.drops()
    reads = []
    real_get = type(mirror.store).get
    monkeypatch.setattr(type(mirror.store), "get", lambda self, key: (reads.append(key), real_get(self, key))[1])
    real_open = Path.open

    def spy_open(self, *a, **k):
        if str(self).startswith(str(mirror.root) + "/"):                 # store reads (code files and the local copies are not)
            reads.append(str(self))
        return real_open(self, *a, **k)
    monkeypatch.setattr(Path, "open", spy_open)
    assert mirror.run(drops=body, drops_sha256=sha(body)) == 0
    assert reads
    for k in reads:
        rel = k[len(str(mirror.root)) + 1:] if k.startswith(str(mirror.root)) else k
        assert rel.startswith((mirror.B.MIRROR_ROOT + "/", mirror.B.OUT + "/")) or rel == D.CAPTION_DROPS_KEY, k
    assert not any("dm70-fresh-v1" in k or "secret" in k for k in reads)


def test_a_written_count_mismatch_writes_nothing(mirror):
    mirror.write()
    with pytest.raises(SystemExit, match="after caption drops"):
        mirror.run(expected_written=dict(clips=len(WRITTEN) + 1, hours=round(sum(TRAIN[c][0] for c in WRITTEN) / 3600, 2),
                                         srt_rows=len(WRITTEN)))
    assert mirror.out() == []


def test_a_duplicate_manifests_member_writes_nothing(mirror):
    """N5 for the manifests archive: a second train.tsv elsewhere in the archive is refused, not silently preferred."""
    mirror.extra_manifest_members = {"other/train.tsv": split_tsv({"0000001-2021.1.4_political.mp4": (3.0, "other")})}
    mirror.write()
    with pytest.raises(SystemExit, match="duplicate manifests member"):
        mirror.run()
    assert mirror.out() == []


# ---- re-review (2026-12-31): adversarial additions -------------------------------------------------------------------------------

def test_dotdot_through_a_symlink_is_refused(tmp_path):
    """``normpath`` is not what the OS resolves when a segment is a symlink: ``filtered/lnk/../raw/x`` normalises to a harmless
    filtered key, but on a directory store whose ``lnk`` points into the mirror it opens the mirror's archive. The ``..`` refusal is
    what stops it (kills mutant M51)."""
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    mirror_raw = D.MIRROR_PREFIXES[0] + "raw/"
    store.put(mirror_raw + "raw_videos.tar.gz", MARK)
    (tmp_path / D.FILTERED_PREFIX).mkdir(parents=True)
    (tmp_path / D.FILTERED_PREFIX / "lnk").symlink_to(tmp_path / mirror_raw, target_is_directory=True)
    key = D.FILTERED_PREFIX + "lnk/../raw/raw_videos.tar.gz"
    assert "dailymoth-70h-full" not in D.posixpath.normpath(key) and store.get(key) == MARK
    with pytest.raises(PermissionError):
        D.guard_key(key)


@pytest.mark.xfail(strict=True, reason="re-review R1: a filtered-prefix key under another root skips the name and MANIFEST checks")
@pytest.mark.parametrize("root", ["sign-translator/", "workspace/sign-translator/", "cache/"])
def test_gap_a_rooted_filtered_key_is_still_checked(root):
    calls = []
    fetch = D.guarded_fetch(lambda key: calls.append(key) or b"{}")
    with pytest.raises((PermissionError, ValueError)):
        fetch(root + D.FILTERED_PREFIX + "clips/0000006-2022.6.14.mp4")      # an evaluation-episode clip name


def test_dropped_names_never_reach_an_output_object_or_the_log(mirror):
    """Privacy: the drop list's clip names and SRT ids stay in the private list. Nothing the pod build writes or logs names them."""
    mirror.write()
    body = mirror.drops()
    doc = json.loads(body)
    names = [d["clip"] for d in doc["clips"]] + [d["id"] for d in doc["srt_rows"]]
    assert sorted(d["clip"] for d in doc["clips"]) == sorted(CAPTION_DROPPED) and names
    logged = []
    assert mirror.run(drops=body, drops_sha256=sha(body), log=lambda *a, **k: logged.append(" ".join(map(str, a)))) == 0
    for k in mirror.out():
        data = mirror.store.get(k).decode("utf-8", "replace")
        if k.endswith("/manifests/srt_allowed.tsv"):                # SRT ids are row prefixes there: check whole rows
            assert not any(line.startswith(i + "\t") for i in (d["id"] for d in doc["srt_rows"]) for line in data.splitlines()), k
            continue
        assert not any(n in data for n in (d["clip"] for d in doc["clips"])), k
    assert not any(n in line for n in names for line in logged)


def test_no_tracked_data_file_is_a_caption_drop_list():
    """The real list is private. No tracked data file (JSON, JSONL, TSV, CSV) may carry its kind, wherever it is placed."""
    import subprocess
    try:
        files = subprocess.run(["git", "ls-files", "*.json", "*.jsonl", "*.tsv", "*.csv"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no git checkout")
    offenders = [f for f in files if (ROOT / f).is_file() and b"dm70-train-caption-drops" in (ROOT / f).read_bytes()]
    assert offenders == []


# ---- archives are downloaded with ranged resume and verified before they are opened (first run, 2026-12-31) --------------------

class Short:
    """A body that ends silently after ``n`` bytes (what the pod saw: tarfile "unexpected end of data"), or raises ``exc`` there."""

    def __init__(self, inner, n: int, exc: Exception | None = None, flip: bool = False) -> None:
        self.inner, self.left, self.exc, self.flip = inner, n, exc, flip

    def read(self, k: int = -1) -> bytes:
        if self.left <= 0:
            if self.exc:
                raise self.exc
            return b""
        b = self.inner.read(min(k if k > 0 else self.left, self.left))
        self.left -= len(b)
        if self.flip and b:
            b = bytes([b[0] ^ 1]) + b[1:]
            self.flip = False
        return b

    def close(self) -> None:
        self.inner.close()


def flaky(plan: list):
    """An opener: the i-th call of each archive follows ``plan[i]`` (None: a full body), and records (archive, start)."""
    calls = []

    def opener(store, key, start):
        import build_dm70_train_filtered as B
        n = sum(1 for k, _ in calls if k == key)
        calls.append((key, start))
        body = B.read_range(store, key, start)
        step = plan[n] if n < len(plan) else None
        return body if step is None else Short(body, **step)
    opener.calls = calls
    return opener


def clean_outputs(mirror) -> dict:
    return {k: mirror.store.get(k) for k in mirror.out() if not k.endswith("MANIFEST.json")}


def test_a_dropped_read_resumes_by_range_and_the_build_completes(mirror):
    """The pod's failure: the R2 body ended early mid-archive. Now the download resumes from the bytes on disk (ranged GET), the
    copy is verified, and the build writes exactly what an undisturbed build writes."""
    mirror.write()
    clips_key = f"{mirror.B.MIRROR}/unblurred_clips.tar.gz"
    size = min(len(mirror.store.get(f"{mirror.B.MIRROR}/{a}")) for a in ("unblurred_clips.tar.gz", "raw_videos.tar.gz"))
    a, b = size // 3, size // 4
    lines = []
    opener = flaky([dict(n=a), dict(n=b, exc=ConnectionError("reset")), None])
    assert mirror.run(opener=opener, log=lambda *x, **k: lines.append(x[0])) == 0
    starts = [s for k, s in opener.calls if k == clips_key]
    assert starts == [0, a, a + b]                                     # resumed where the copy ended, never from 0 again
    assert sum("resuming" in line for line in lines) == 4              # two per archive
    first = clean_outputs(mirror)
    (mirror.root / mirror.B.OUT / "MANIFEST.json").unlink()
    assert mirror.run() == 0 and clean_outputs(mirror) == first      # an undisturbed rerun: the same objects
    assert not list(mirror.workdir.iterdir())                          # copies deleted after their pass


def test_a_persistent_failure_stops_before_any_write_and_keeps_the_partial_copy(mirror):
    mirror.write()
    opener = flaky([dict(n=3)] * 50)
    with pytest.raises(SystemExit, match="download failed"):
        mirror.run(opener=opener)
    assert mirror.out() == []                                          # the clips archive is fetched before any write
    part = mirror.workdir / "unblurred_clips.tar.gz.part"
    assert part.stat().st_size == 3 * mirror.B.DOWNLOAD_ATTEMPTS
    assert mirror.run() == 0                                           # the next run resumes from the partial copy
    assert not part.exists()


def test_a_corrupted_resumed_range_is_deleted_and_nothing_is_written(mirror):
    mirror.write()
    with pytest.raises(SystemExit, match="SHA-256"):
        mirror.run(opener=flaky([dict(n=40), dict(n=10 ** 9, flip=True)]))
    assert mirror.out() == [] and not list(mirror.workdir.glob("unblurred_clips*"))


def test_a_longer_object_is_refused_without_looping(mirror):
    mirror.write()
    key = f"{mirror.B.MIRROR}/unblurred_clips.tar.gz"
    pin = mirror.B.MIRROR_MANIFEST
    doc = json.loads(mirror.store.get(pin[0]))
    for o in doc["objects"]:
        if o["key"] == key:
            o["bytes"] -= 1
    body = json.dumps(doc).encode()
    mirror.store.put(pin[0], body)
    mirror.mp.setattr(mirror.B, "MIRROR_MANIFEST", (pin[0], sha(body)))
    mirror.freeze_mirror_manifest = True
    with pytest.raises(SystemExit, match="longer than"):
        mirror.run()
    assert mirror.out() == [] and not list(mirror.workdir.glob("unblurred_clips*"))


def test_a_verified_local_copy_is_reused_and_a_bad_one_is_replaced(mirror):
    mirror.write()
    assert mirror.run(keep_archives=True) == 0
    assert sorted(p.name for p in mirror.workdir.iterdir()) == ["raw_videos.tar.gz", "unblurred_clips.tar.gz"]
    (mirror.root / mirror.B.OUT / "MANIFEST.json").unlink()

    def never(store, key, start):
        raise AssertionError("a verified local copy must be reused")
    assert mirror.run(keep_archives=True, opener=never) == 0
    (mirror.root / mirror.B.OUT / "MANIFEST.json").unlink()
    copy = mirror.workdir / "unblurred_clips.tar.gz"
    data = copy.read_bytes()
    copy.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))               # same size, other bytes
    opener = flaky([])
    assert mirror.run(opener=opener) == 0
    assert [k for k, _ in opener.calls] == [f"{mirror.B.MIRROR}/unblurred_clips.tar.gz"]   # only the bad copy was fetched again


def test_too_little_disk_stops_before_the_download(mirror, monkeypatch):
    import collections
    import shutil
    mirror.write()
    monkeypatch.setattr(shutil, "disk_usage", lambda p: collections.namedtuple("u", "total used free")(1, 1, 10))
    with pytest.raises(SystemExit, match="not enough free disk"):
        mirror.run()
    assert mirror.out() == []


def test_a_rerun_after_a_partial_build_rereads_every_written_clip(mirror, monkeypatch):
    """The prefix already holds clips from an interrupted run: the rerun compares each one byte for byte with its verified archive
    member (write-once) before going on, and a clip stored with other bytes stops it."""
    mirror.write()
    real, calls = mirror.B.write_once, []

    def dies_after_two(store, key, payload):
        calls.append(key)
        if len(calls) > 2:
            raise ConnectionError("pod lost")
        return real(store, key, payload)
    monkeypatch.setattr(mirror.B, "write_once", dies_after_two)
    with pytest.raises(ConnectionError):
        mirror.run()
    monkeypatch.setattr(mirror.B, "write_once", real)
    before = sorted(mirror.out())
    assert len(before) == 2 and not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")
    reads = []
    real_get = type(mirror.store).get
    monkeypatch.setattr(type(mirror.store), "get", lambda self, key: (reads.append(key), real_get(self, key))[1])
    assert mirror.run() == 0
    assert all(k in reads for k in before)                             # each pre-written clip was read back and compared
    monkeypatch.setattr(type(mirror.store), "get", real_get)
    (mirror.root / mirror.B.OUT / "MANIFEST.json").unlink()
    mirror.store.put(before[0], b"OK|other bytes")
    with pytest.raises(SystemExit, match="write-once"):
        mirror.run()
    assert not mirror.store.exists(f"{mirror.B.OUT}/MANIFEST.json")
