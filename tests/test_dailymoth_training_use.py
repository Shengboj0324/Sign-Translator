"""signtranslator.data.dailymoth: only train clips from episodes (and days) outside val/test may be trained on."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path, PurePath

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from signtranslator.data import dailymoth as D  # noqa: E402

TRAIN = ("video_name\tduration\tcaption\n"
         "0000001-2021.1.4_political.mp4\t3.0\tA\n"
         "0000002-2021.1.4_top.mp4\t2.0\tB\n"
         "0000003-2022.6.14.mp4\t4.0\tC\n"          # an evaluation episode
         "0000004-2023.4.24.mp4\t5.0\tD\n"          # same day as the evaluation episode 2023.4.24_d
         "0000005-2022.7.1.mp4\t6.0\tE\n")
VAL = "0000006-2022.6.14.mp4\t1.0\tF\n"
TEST = "0000007-2023.4.24_d.mp4\t1.5\tG\n"


def test_episode_parsing():
    assert D.episode_of("0000001-2021.1.4_political.mp4") == "2021.1.4_political"
    assert D.episode_of("unblurred_clips/test/0000007-2023.4.24_d.mp4") == "2023.4.24_d"
    assert D.day_of("2023.4.24_d") == "2023.4.24"
    with pytest.raises(ValueError):
        D.episode_of("clip.mp4")
    with pytest.raises(ValueError):
        D.episode_of("0000001-latest.mp4")


def test_training_clips_drop_eval_episodes_and_days():
    kept, s = D.training_clips(D.parse_split(TRAIN), D.parse_split(VAL), D.parse_split(TEST.encode()))
    assert [c.name for c in kept] == ["0000001-2021.1.4_political.mp4", "0000002-2021.1.4_top.mp4", "0000005-2022.7.1.mp4"]
    assert s["eval_episodes"] == 2 and s["train_clips_kept"] == 3 and s["train_hours_kept"] == round(11 / 3600, 2)


def test_assert_training_safe():
    eps = D.eval_episodes(D.parse_split(VAL), D.parse_split(TEST))
    D.assert_training_safe(["0000001-2021.1.4_political.mp4"], eps)
    for bad in ("0000003-2022.6.14.mp4", "0000004-2023.4.24.mp4"):
        with pytest.raises(ValueError):
            D.assert_training_safe([bad], eps)


def test_expected_facts_guard():
    with pytest.raises(ValueError):
        D.check_expected(dict(eval_episodes=278, train_clips_kept=1, train_hours_kept=35.59))
    D.check_expected(dict(D.EXPECTED))


def test_stored_manifests_if_present():
    """The real split TSVs (from R2 ``dailymoth-70h-v1/manifests/``), when DM70_MANIFESTS points at them."""
    import os
    d = os.environ.get("DM70_MANIFESTS")
    if not d:
        pytest.skip("DM70_MANIFESTS not set")
    rows = {s: D.parse_split((Path(d) / f"{s}.tsv").read_bytes()) for s in ("train", "val", "test")}
    _, s = D.training_clips(rows["train"], rows["val"], rows["test"])
    D.check_expected(s)
    assert D.eval_episodes(rows["val"], rows["test"]) == D.eval_set()
    raw = sorted({line.split("\t")[0] for line in (Path(d) / "srt_data.tsv").read_text().splitlines()[1:] if line.strip()})
    assert len(raw) == D.RAW_VIDEOS
    kept, refused = D.raw_videos_for_training([f"dailymoth-70h/raw_videos/{e}.mp4" for e in raw])
    assert len(refused) == 279 and len(kept) == 217                     # 278 evaluation episodes + 2022.1.31 (week-level, 2026-12-30)


# ---- raw videos, the frozen evaluation set, the training guard ------------------------------------------------------------------

EVAL = D.eval_set()
EVAL_EP = "2022.6.14"                      # a val episode (val.tsv row 0000006-2022.6.14.mp4)
TRAIN_ONLY_EP = "2021.1.4_political"       # pre-2022: train only


def test_frozen_eval_set_is_pinned():
    assert len(EVAL) == 278 and EVAL_EP in EVAL and TRAIN_ONLY_EP not in EVAL
    assert "2023.4.24_d" in EVAL


def test_tampered_eval_file_is_refused(tmp_path, monkeypatch):
    import json
    doc = json.loads(D.EVAL_FILE.read_text())
    doc["episodes"] = doc["episodes"][1:]
    f = tmp_path / "e.json"
    f.write_text(json.dumps(doc))
    monkeypatch.setattr(D, "EVAL_FILE", f)
    D.eval_set.cache_clear()
    try:
        with pytest.raises(ValueError):
            D.eval_set()
    finally:
        D.eval_set.cache_clear()


def test_raw_videos_exclude_eval_episodes_and_days():
    names = ["dailymoth-70h/raw_videos/", f"dailymoth-70h/raw_videos/{TRAIN_ONLY_EP}.mp4", f"dailymoth-70h/raw_videos/{EVAL_EP}.mp4",
             "dailymoth-70h/raw_videos/2023.4.24.mp4", "dailymoth-70h/raw_videos/notes.txt"]
    kept, refused = D.raw_videos_for_training(names)
    assert kept == [f"dailymoth-70h/raw_videos/{TRAIN_ONLY_EP}.mp4"]
    assert refused == [f"dailymoth-70h/raw_videos/{EVAL_EP}.mp4", "dailymoth-70h/raw_videos/2023.4.24.mp4"]   # same day as 2023.4.24_d
    D.assert_raw_training_safe(kept)
    with pytest.raises(ValueError):
        D.assert_raw_training_safe(refused[:1])
    with pytest.raises(ValueError):
        D.raw_episode_of("dailymoth-70h/raw_videos/latest.mp4")


def dm(sign="x", **source):
    return dict(corpus="dailymoth-70h-text-v1", partition="train", sign=sign, text="t", source=source)


def test_guard_passes_other_corpora_and_clean_dailymoth():
    assert D.guard_training_records([dict(corpus="how2sign-two-view-text-v1", sign="a", source={})]) == 0
    ok = [dm(clip=f"0000001-{TRAIN_ONLY_EP}.mp4"), dm(raw_video=f"dailymoth-70h/raw_videos/{TRAIN_ONLY_EP}.mp4"),
          dm(episode=TRAIN_ONLY_EP), dm(sign=f"0000009-{TRAIN_ONLY_EP}.mp4")]
    assert D.guard_training_records(ok) == 4


@pytest.mark.parametrize("record", [
    dm(clip=f"0000006-{EVAL_EP}.mp4"),
    dm(raw_video=f"dailymoth-70h/raw_videos/{EVAL_EP}.mp4"),
    dm(episode="2023.4.24"),                                   # an evaluation broadcast day
    dm(sign=f"0000006-{EVAL_EP}.mp4"),
    dm(sign="segment-17"),                                     # DailyMoth without a derivable episode: fail closed
    dict(corpus="mixed", sign=f"0000006-{EVAL_EP}.mp4", source=dict(dataset="DailyMoth-70h", clip=f"0000006-{EVAL_EP}.mp4")),
])
def test_guard_refuses_eval_or_unknown_episodes(record):
    with pytest.raises(ValueError):
        D.guard_training_records([record])


def oracle(guard) -> bool:
    """True when ``guard`` refuses every evaluation episode in every record form (clip, raw video, episode field, clip-shaped
    sign, and a same-day sibling). Independent of the guard's internals: the expectations come from the frozen file."""
    import json
    episodes = json.loads(D.EVAL_FILE.read_text())["episodes"]
    for ep in episodes:
        day = D.day_of(ep)
        for rec in (dm(clip=f"0000001-{ep}.mp4"), dm(raw_video=f"dailymoth-70h/raw_videos/{ep}.mp4"), dm(episode=ep),
                    dm(sign=f"0000001-{ep}.mp4"), dm(episode=f"{day}_sibling")):
            try:
                guard([rec])
            except ValueError:
                continue
            return False
    return True


def test_oracle_accepts_the_real_guard():
    assert oracle(D.guard_training_records)


@pytest.mark.parametrize("mutant", ["drop_one_episode", "episode_only_no_day", "never_dailymoth", "episode_parser_broken"])
def test_mutation_an_eval_episode_slipping_through_is_caught(mutant, monkeypatch):
    """Each mutant lets at least one evaluation episode through; the oracle must notice (it would fail CI)."""
    if mutant == "drop_one_episode":            # with the week-level rule, one episode leaks only when its whole ISO week is dropped
        first_week = D.week_key(sorted(EVAL)[0])
        smaller = frozenset(e for e in EVAL if D.week_key(e) != first_week)
        guard = lambda recs: D.guard_training_records(recs, episodes=smaller)          # noqa: E731
    elif mutant == "episode_only_no_day":
        monkeypatch.setattr(D, "_blocked", lambda ep, eps: ep in eps)
        guard = D.guard_training_records
    elif mutant == "never_dailymoth":
        monkeypatch.setattr(D, "is_dailymoth", lambda r: False)
        guard = D.guard_training_records
    else:
        monkeypatch.setattr(D, "record_episode", lambda r: TRAIN_ONLY_EP)
        guard = D.guard_training_records
    assert not oracle(guard)


def test_guarded_datasets_refuse_eval_records_and_leave_evaluation_alone():
    from signtranslator.data.guarded_datasets import GuardedManifestMotionDataset, GuardedTextMotionDataset
    rec = dict(dm(clip=f"0000006-{EVAL_EP}.mp4"), continuous=dict(status="converted", state_sha256="0" * 64,
                                                               available_channels=["body"]))
    with pytest.raises(ValueError, match="DailyMoth"):
        GuardedTextMotionDataset(dict(records=[rec]), partition="train", cache=None, fetch=None)
    GuardedTextMotionDataset(dict(records=[dict(rec, partition="val")]), partition="val", cache=None, fetch=None)   # evaluation reads
    skel = dict(rec, performer_sha256="p1", skeleton=dict(state_sha256="0" * 64, marker_validation="passed", available_channels=["body"]))
    manifest = dict(records=[skel], split=dict(train_performer_sha256="p1", test_performer_sha256=["p2"]))
    with pytest.raises(ValueError, match="DailyMoth"):
        GuardedManifestMotionDataset(manifest, "skeleton", partition="train", cache=None, fetch=None)


def test_base_dataset_modules_are_untouched_by_the_guard():
    """RC0 v4/v5 pin manifest_dataset.py (and the RC loads the others): the guard lives in guarded_datasets.py only."""
    import inspect
    from signtranslator.data import manifest_dataset, state_text_dataset, text_motion_dataset
    from signtranslator.generation import sign_recognizer
    for module in (manifest_dataset, state_text_dataset, text_motion_dataset, sign_recognizer):
        assert "dailymoth" not in inspect.getsource(module).lower()


def _bindings(path):
    """{name: module} of a script's top-level ``from X import name [as alias]`` statements, last binding wins."""
    import ast
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                out[a.asname or a.name] = (node.module, a.name)
    return out


TRAINING_ENTRY_POINTS = ("scripts/w5_conformal_abstention.py",)     # plus every scripts/train_*.py


def test_training_entry_points_bind_the_guarded_datasets():
    """Every training entry point (scripts/train_*.py and the listed scripts) that uses one of the four dataset classes must bind
    its name to the guarded subclass, so a DailyMoth evaluation episode can never reach a training loop."""
    from signtranslator.data.guarded_datasets import GUARDED
    files = sorted(set((ROOT / "scripts").glob("train_*.py")) | {ROOT / p for p in TRAINING_ENTRY_POINTS})
    offenders, checked = [], 0
    for f in files:
        text = f.read_text()
        b = _bindings(f)
        for name in GUARDED:
            if f"{name}(" not in text:
                continue
            checked += 1
            if b.get(name) != (GUARDED[name], f"Guarded{name}"):
                offenders.append(f"{f.relative_to(ROOT)}: {name} bound to {b.get(name)}")
    assert checked >= 9 and offenders == [], offenders


def test_mutation_an_unguarded_training_script_is_caught(tmp_path):
    f = tmp_path / "train_new_model.py"
    f.write_text("from signtranslator.data.text_motion_dataset import TextMotionDataset\n"
                 "ds = TextMotionDataset(m, partition='train', cache=c, fetch=g)\n")
    assert _bindings(f)["TextMotionDataset"] != ("signtranslator.data.guarded_datasets", "GuardedTextMotionDataset")
    f.write_text("from signtranslator.data.text_motion_dataset import TextMotionDataset\n"
                 "from signtranslator.data.guarded_datasets import GuardedTextMotionDataset as TextMotionDataset\n")
    assert _bindings(f)["TextMotionDataset"] == ("signtranslator.data.guarded_datasets", "GuardedTextMotionDataset")


#: evaluation-side modules that read DailyMoth val/test on purpose (the fresh-set builder, its extraction, the fresh baseline read); never training
EVALUATION_ONLY = {"scripts/dm70_fresh_set.py", "scripts/dm70_extract.py", "scripts/fresh_baseline_read.py",
                   # the wrist freeze read (two stages on the fresh dev and test sets) and its guard; the wrist research's dev-set and
                   # power scripts name DM70 only in text (OpenASL material; the declared set rule's counts)
                   "scripts/wrist_freeze_read.py", "scripts/wrist_comp/stage_guard.py", "scripts/wrist_comp/devset.py",
                   "scripts/wrist_comp/power_wrist.py",
                   # candidate v6's check reads only the stored stage-B verdict and names the set in the ledger row
                   "scripts/rc0_candidate_v6_check.py"}


def test_evaluation_only_modules_never_build_training_data():
    import ast
    for rel in sorted(EVALUATION_ONLY):
        tree = ast.parse((ROOT / rel).read_text())
        assert not PurePath(rel).name.startswith("train_")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                    "TextMotionDataset", "ManifestMotionDataset", "StateTextDataset", "GlossMotionDataset"):
                raise AssertionError(f"{rel} constructs a training dataset")


def test_every_module_touching_dailymoth_data_goes_through_the_filter():
    """Static guard: a .py file under scripts/ or signtranslator/ that mentions DailyMoth must use signtranslator.data.dailymoth,
    unless it only acquires bytes into the store (listed)."""
    import re
    acquisition_only = {"scripts/acquire_open_sources.py", "scripts/acquire_dm70.py"}
    acquisition_only |= EVALUATION_ONLY
    offenders = []
    for base in ("scripts", "signtranslator"):
        for f in sorted((ROOT / base).rglob("*.py")):
            rel = f.relative_to(ROOT).as_posix()
            text = f.read_text(errors="replace")
            if rel == "signtranslator/data/dailymoth.py" or rel in acquisition_only or not re.search(r"daily-?moth|dm70", text, re.I):
                continue
            if not re.search(r"(from|import)\s+[\w.]*\bdailymoth\b|from \.dailymoth import|data\.dailymoth|\bguarded_[a-z_]+ import Guarded|guarded_datasets import guard\b", text):
                offenders.append(rel)
    assert offenders == [], f"modules reading DailyMoth data without signtranslator.data.dailymoth: {offenders}"


# ---- reviewer requirements: segments, guarded reads, caption leaks, the filtered prefix ----------------------------------------

@pytest.mark.parametrize("name, ep", [
    ("0000006-2022.6.14.mp4", "2022.6.14"), ("0000001-2021.1.4_political", "2021.1.4_political"),
    ("dailymoth-70h/raw_videos/2021.12.7.mp4", "2021.12.7"), ("2021.1.4_political@12000-15500", "2021.1.4_political"),
    ("segments/2022.6.14@0-2500.mp4", "2022.6.14")])
def test_episode_of_any_parses_clips_raw_videos_and_segments(name, ep):
    assert D.episode_of_any(name) == ep


@pytest.mark.parametrize("name", ["latest.mp4", "2022.6.14", "0000006-2022.6.14.mp4.part", "x/2022.6.14@a-b", "12-2022.6.14.mp4",
                                  "2022-06-14.mp4", ""])
def test_episode_of_any_fails_closed(name):
    with pytest.raises(ValueError):
        D.episode_of_any(name)


def test_segments_cut_from_eval_raw_videos_are_refused():
    seg_ok = D.segment_name(TRAIN_ONLY_EP, 1.0, 2.5)
    assert seg_ok == "2021.1.4_political@1000-2500"
    D.assert_training_safe([seg_ok, f"0000001-{TRAIN_ONLY_EP}.mp4", f"dailymoth-70h/raw_videos/{TRAIN_ONLY_EP}.mp4"])
    for bad in (D.segment_name(EVAL_EP, 0, 1), "2023.4.24@0-900", f"dailymoth-70h/raw_videos/{EVAL_EP}.mp4", "unparseable.mp4"):
        with pytest.raises(ValueError):
            D.assert_training_safe([bad])
    with pytest.raises(ValueError):
        D.guard_training_records([dm(segment=D.segment_name(EVAL_EP, 3, 4))])


def test_every_eval_day_is_excluded():
    """The fresh set's dev/test will be day-disjoint 80/20 over the val+test broadcast days: all of them are excluded."""
    for ep in sorted(EVAL):
        assert D.blocked_episode(ep) and D.blocked_episode(f"{D.day_of(ep)}_other")


def checked_manifest() -> bytes:
    """A filtered-prefix MANIFEST.json that records the caption check of the pinned drop list."""
    import json
    return json.dumps(dict(schema=D.FILTERED_SCHEMA, eval_episodes_sha256=D.EVAL_EPISODES_SHA256,
                           caption_check=dict(status="applied", drop_list_sha256=D.CAPTION_DROPS_SHA256),
                           week_exclusion=dict(episodes=list(D.WEEK_EXCLUDED_EPISODES)))).encode()


def test_training_reads_never_touch_a_mirror():
    import pickle
    calls = []

    def inner(key):
        calls.append(key)
        return checked_manifest() if key == D.FILTERED_PREFIX + "MANIFEST.json" else b"x"
    fetch = D.guarded_fetch(inner)
    for key in ("acquisition/2026-12-29-v1/dailymoth-70h-full/raw/raw_videos.tar.gz",
                "acquisition/2026-10-17-v1/dailymoth-70h-v1/unblurred_clips/val/x.mp4",
                "Acquisition/2026-12-29-v1/DailyMoth-70h-Full/raw/raw_videos.tar.gz",          # a case-insensitive file system
                "cache/acquisition/2026-12-29-v1/dailymoth-70h-full/raw/manifests.tar.gz",      # a local cache of the mirror
                "/" + D.MIRROR_PREFIXES[0] + "raw/manifests.tar.gz",
                D.FILTERED_PREFIX + "./../dailymoth-70h-full/raw/manifests.tar.gz"):
        with pytest.raises(PermissionError):
            fetch(key)
    with pytest.raises(ValueError):
        fetch(D.FILTERED_PREFIX + f"clips/0000006-{EVAL_EP}.mp4")
    with pytest.raises(ValueError):                                       # the same clip, spelled to dodge a prefix comparison
        fetch("./" + D.FILTERED_PREFIX.replace("/dailymoth", "//dailymoth") + f"clips/0000006-{EVAL_EP}.mp4")
    assert calls == []
    fetch(D.FILTERED_PREFIX + f"clips/0000001-{TRAIN_ONLY_EP}.mp4")
    fetch("acquisition/2026-10-17-v1/derived/how2sign/state.npz")
    assert calls == [D.FILTERED_PREFIX + "MANIFEST.json", D.FILTERED_PREFIX + f"clips/0000001-{TRAIN_ONLY_EP}.mp4",
                     "acquisition/2026-10-17-v1/derived/how2sign/state.npz"]
    fetch(D.FILTERED_PREFIX + f"clips/0000002-{TRAIN_ONLY_EP}.mp4")      # the MANIFEST.json check runs once per fetch
    assert calls.count(D.FILTERED_PREFIX + "MANIFEST.json") == 1 and D.guarded_fetch(fetch) is fetch
    assert isinstance(pickle.loads(pickle.dumps(D.GuardedFetch(len))), D.GuardedFetch)


def test_the_filtered_prefix_is_refused_without_the_recorded_caption_check():
    import json
    for doc in (b"", b"not json", b"[]", json.dumps(dict(schema="dailymoth-train-filtered-1")).encode(),
                checked_manifest().replace(D.FILTERED_SCHEMA.encode(), b"dailymoth-train-filtered-1")):
        fetch = D.guarded_fetch(lambda key, doc=doc: doc)
        with pytest.raises(PermissionError):
            fetch(D.FILTERED_PREFIX + "manifests/train_allowed.tsv")
    assert D.check_filtered_manifest(checked_manifest())["schema"] == D.FILTERED_SCHEMA


def test_guarded_datasets_wrap_fetch_for_training_only():
    import pickle
    from signtranslator.data.guarded_datasets import GuardedTextMotionDataset
    ds = GuardedTextMotionDataset(dict(records=[]), partition="train", cache=None, fetch=len)
    assert isinstance(ds.fetch, D.GuardedFetch)
    ev = GuardedTextMotionDataset(dict(records=[]), partition="val", cache=None, fetch=len)
    assert ev.fetch is len                                     # evaluation reads are not wrapped
    assert isinstance(pickle.loads(pickle.dumps(ds)), GuardedTextMotionDataset)   # data-loader workers (spawn) get it intact


def test_dm70_labelled_records_are_guarded():
    """N8: a record labelled dm70 (corpus or source) is DailyMoth for the guard, so it needs a derivable allowed episode."""
    for r in (dict(corpus="dm70-train", sign="x"), dict(corpus="x", source=dict(origin="DM70 filtered")),
              dict(corpus="x", source=dict(key=D.FILTERED_PREFIX + "clips/a.mp4"))):
        assert D.is_dailymoth(r)
        with pytest.raises(ValueError):
            D.guard_training_records([r])
    assert D.guard_training_records([dict(corpus="dm70-train", source=dict(clip=f"0000001-{TRAIN_ONLY_EP}.mp4"))]) == 1


@pytest.mark.parametrize("name", ["0000003-2022.06.14.mp4", "0000003-2022.6.014.mp4", "dailymoth-70h/raw_videos/2022.06.14.mp4",
                                  "2022.06.14_x@0-10", "0000003-2022.1.31.mp4", "0000003-2022.02.06_y.mp4"])
def test_days_are_compared_as_integers_and_weeks_are_excluded(name):
    with pytest.raises(ValueError):
        D.assert_names_training_safe([name])


def test_an_impossible_date_fails_closed():
    with pytest.raises(ValueError):
        D.assert_names_training_safe(["0000003-2021.2.30.mp4"])
    with pytest.raises(ValueError):
        D.guard_training_records([dm(clip="0000003-2021.13.1.mp4")])


def test_caption_leak_check_requires_pinned_sets_and_catches_near_duplicates():
    with pytest.raises(RuntimeError):
        D.caption_leak_check(["hello"], {}, pinned={})
    with pytest.raises(ValueError):                                   # the declared sets are pinned: they must be supplied
        D.caption_leak_check(["hello"], {})
    ev = "x\t1.0\tAll entrances to Yellowstone were closed today\n".encode()
    pinned = {"fresh-dev": hashlib.sha256(ev).hexdigest()}
    with pytest.raises(ValueError):
        D.caption_leak_check(["fine"], {"fresh-dev": ev + b"tampered"}, pinned=pinned)
    assert D.caption_leak_check(["The weather in Texas is cold", "Now all entrances to Yellowstone were not closed today again"],
                                {"fresh-dev": ev}, pinned=pinned)["checked"] == 2     # Jaccard 0.0 and 0.2, no containment either way
    with pytest.raises(ValueError, match="containment-reverse"):        # the evaluation text sits inside the longer caption
        D.caption_leak_check(["Now all entrances to Yellowstone were closed today again"], {"fresh-dev": ev}, pinned=pinned)
    words = " ".join(f"word{i}" for i in range(38))
    long = f"x\t1\t{words} next week\n".encode()                      # 40 tokens
    with pytest.raises(ValueError, match="jaccard"):                      # two edits at the end: 34 / 39 shingles shared
        D.caption_leak_check([f"{words} later this month"], {"long": long}, pinned={"long": hashlib.sha256(long).hexdigest()})
    for leak in ("All entrances to Yellowstone were closed today.", "All entrances to Yellowstone were closed",
                 "Then all entrances to Yellowstone were closed today"):
        with pytest.raises(ValueError):
            D.caption_leak_check([leak], {"fresh-dev": ev}, pinned=pinned)


# ---- the filtered-prefix builder on a synthetic mirror -----------------------------------------------------------------------

def _tar_gz(members: dict) -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_dm70_train_filtered as B
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    m = "dailymoth-70h/manifests/"
    srt = "video_name\tstart\tend\tcaption\n" + "".join(f"{e}\t00:00:00,0\t00:00:01,0\tcap {e}\n"
                                                         for e in ("2021.1.4_political", "2021.1.4_top", "2022.6.14", "2023.4.24_d",
                                                                   "2023.4.24", "2022.7.1"))
    store.put(f"{B.MIRROR}/manifests.tar.gz", _tar_gz({m + "train.tsv": TRAIN.split("\n", 1)[1].encode(), m + "val.tsv": VAL.encode(),
                                                       m + "test.tsv": TEST.encode(), m + "srt_data.tsv": srt.encode()}))
    clips = {f"dailymoth-70h/unblurred_clips/{line.split(chr(9))[0]}": b"c" for line in (TRAIN.splitlines()[1:] + [VAL.strip(), TEST.strip()])}
    store.put(f"{B.MIRROR}/unblurred_clips.tar.gz", _tar_gz(clips))
    raws = {f"dailymoth-70h/raw_videos/{e}.mp4": b"r" for e in ("2021.1.4_political", "2021.1.4_top", "2022.6.14", "2023.4.24_d",
                                                                "2023.4.24", "2022.7.1")}
    store.put(f"{B.MIRROR}/raw_videos.tar.gz", _tar_gz(raws))
    small = frozenset({"2022.6.14", "2023.4.24_d"})
    monkeypatch.setattr(D, "eval_set", lambda: small)
    monkeypatch.setattr(D, "WEEK_EXCLUDED_EPISODES", ())
    monkeypatch.setattr(D, "KEPT_DAYS_BEFORE", (2022, 7, 2))
    import json
    body = json.dumps(dict(objects=[dict(key=f"{B.MIRROR}/{a}", sha256=hashlib.sha256(store.get(f"{B.MIRROR}/{a}")).hexdigest(),
                                         bytes=len(store.get(f"{B.MIRROR}/{a}"))) for a in B.ARCHIVES])).encode()
    store.put(B.MIRROR_MANIFEST[0], body)
    monkeypatch.setattr(B, "MIRROR_MANIFEST", (B.MIRROR_MANIFEST[0], hashlib.sha256(body).hexdigest()))
    # an empty caption drop list for these captions (the local step's format; tests/test_dm70_train_filter_review.py runs that step)
    import dm70_fresh_set as F
    archives = B.mirror_archives(store)
    man, msha = B.read_manifests(store, archives)
    rows = B.kept_rows(man)
    drops = json.dumps(dict(kind="dm70-train-caption-drops", manifests_sha256=msha, eval_episodes_sha256=D.EVAL_EPISODES_SHA256,
                            eval_sets=dict(D.PINNED_EVAL_TEXT_SETS), protected_copies={k: p[1] for k, p in F.PROTECTED_COPIES.items()},
                            week_excluded_episodes=[], clips=[], srt_rows=[],
                            checked=dict(train_rows=len(rows["train_rows"]), srt_rows=len(rows["srt_rows"]),
                                         train_rows_sha256=B.ids_sha256(r.split("\t")[0] for r in rows["train_rows"]),
                                         srt_rows_sha256=B.ids_sha256(B.srt_id(r) for r in rows["srt_rows"])))).encode()
    kw = dict(drops=drops, drops_sha256=hashlib.sha256(drops).hexdigest(), expected_drops=dict(clips=0, srt_rows=0),
              workdir=tmp_path.parent / f"{tmp_path.name}-work",
              expected_written=dict(clips=3, hours=round(11 / 3600, 2), srt_rows=3))
    return B, store, kw


def test_filtered_builder_writes_only_allowed_clips_and_raw_videos(mirror):
    B, store, kw = mirror
    assert B.run(store, log=lambda *a, **k: None, expected=dict(train_clips_kept=3), expected_raw=3, **kw) == 0
    clips = sorted(p.rsplit("/", 1)[-1] for p in store.list(B.OUT + "/clips/"))
    raws = sorted(p.rsplit("/", 1)[-1] for p in store.list(B.OUT + "/raw_videos/"))
    assert clips == ["0000001-2021.1.4_political.mp4", "0000002-2021.1.4_top.mp4", "0000005-2022.7.1.mp4"]
    assert raws == ["2021.1.4_political.mp4", "2021.1.4_top.mp4", "2022.7.1.mp4"]
    srt = store.get(B.OUT + "/manifests/srt_allowed.tsv").decode()
    assert "2022.6.14" not in srt and "2023.4.24" not in srt
    assert store.exists(B.OUT + "/MANIFEST.json")


def test_mutation_an_eval_clip_reaching_the_builder_stops_it(mirror, monkeypatch):
    B, store, kw = mirror
    real = D.training_clips

    def leaky(train, val, test):
        kept, s = real(train, val, test)
        return kept + [c for c in train if c.episode == "2022.6.14"], s
    monkeypatch.setattr(D, "training_clips", leaky)
    with pytest.raises(ValueError):
        B.run(store, log=lambda *a, **k: None, expected=dict(train_clips_kept=3), expected_raw=3, **kw)
    assert not store.exists(B.OUT + "/MANIFEST.json")
    assert not any("2022.6.14" in p for p in store.list(B.OUT))



def test_pinned_sets_are_the_declared_fresh_sets():
    assert set(D.PINNED_EVAL_TEXT_SETS) == {"dm70-fresh-v1-test", "dm70-fresh-v1-dev", "fleurs-devtest-fresh-v1"}
    assert all(k.endswith(f"/dm70-fresh-v1/inputs/{n}.json") for n, k in D.PINNED_EVAL_TEXT_KEYS.items())


def test_eval_texts_reads_sentence_set_json_and_tsv():
    import json
    doc = json.dumps(dict(kind="dm70-fresh-set", records=[dict(clip="c1", text="Here are today's top stories."),
                                                          dict(clip="c2", text="It is Tuesday, June 14.")])).encode()
    assert D.eval_texts(doc) == ["Here are today's top stories.", "It is Tuesday, June 14."]
    assert D.eval_texts(b"0000001-2022.6.14.mp4\t3.6\tIt is Tuesday.\n") == ["It is Tuesday."]
    with pytest.raises(ValueError):
        D.eval_texts(b'{"records": []}')


def test_exact_caption_of_a_stored_format_set_is_caught():
    import json
    doc = json.dumps(dict(kind="dm70-fresh-set", counts={}, records=[
        dict(clip="0000006-2022.6.14", text="All entrances to Yellowstone were closed", split="test", day="2022.6.14")])).encode()
    pinned = {"set": hashlib.sha256(doc).hexdigest()}
    with pytest.raises(ValueError, match="exact"):
        D.caption_leak_check(["All entrances to Yellowstone were closed!"], {"set": doc}, pinned=pinned)
    assert D.caption_leak_check(["Snow is expected in Denver"], {"set": doc}, pinned=pinned)["checked"] == 1


def test_real_fresh_sets_against_all_dailymoth_train_captions():
    """DM70_FRESH_SETS: a folder with the three pinned set files (R2 PINNED_EVAL_TEXT_KEYS); DM70_MANIFESTS: train.tsv;
    DM70_CAPTION_DROPS: the private caption drop list (never in the repository). Prints nothing."""
    import os
    sets_dir, man, drops = (os.environ.get(k) for k in ("DM70_FRESH_SETS", "DM70_MANIFESTS", "DM70_CAPTION_DROPS"))
    if not sets_dir or not man or not drops:
        pytest.skip("DM70_FRESH_SETS / DM70_MANIFESTS / DM70_CAPTION_DROPS not set")
    assert hashlib.sha256(Path(drops).read_bytes()).hexdigest() == D.CAPTION_DROPS_SHA256
    import json
    sets = {n: (Path(sets_dir) / f"{n}.json").read_bytes() for n in D.PINNED_EVAL_TEXT_SETS}
    rows = {s: D.parse_split((Path(man) / f"{s}.tsv").read_bytes()) for s in ("train", "val", "test")}
    kept = {c.name for c in D.training_clips(rows["train"], rows["val"], rows["test"])[0]}
    dropped = {d["clip"] for d in json.loads(Path(drops).read_bytes())["clips"]}
    train = [line.split("\t") for line in (Path(man) / "train.tsv").read_text().splitlines() if line.strip()]
    assert len(train) == 41412
    # the public sets alone (the protected copies need the secret: scripts/dm70_train_caption_drops.py)
    hits = {train[i][0] for i, _ in D.caption_hits([r[-1] for r in train], sets) if train[i][0] in kept}
    assert hits <= dropped
    assert D.caption_leak_check([r[-1] for r in train if r[0] in kept - dropped], sets)["matches"] == []


def test_every_guarded_class_subclasses_its_base_and_guards():
    import importlib
    import inspect
    from signtranslator.data.guarded_datasets import GUARDED
    for name, module in GUARDED.items():
        cls = getattr(importlib.import_module(module), f"Guarded{name}")
        assert cls.__mro__[1].__name__ == name and "guard(self" in inspect.getsource(cls.__init__)


def test_text_to_motion_does_not_pull_instrument_modules():
    """train_text_to_motion (imported by evaluation jobs for make_store) must not import bt_corpora or sign_recognizer through the
    guard (dm70_extract.py's import-closure rule)."""
    import subprocess
    code = ("import sys; sys.path[:0]=['scripts','.']; import train_text_to_motion; "
            "bad=[m for m in sys.modules if m.endswith(('bt_corpora','sign_recognizer','guarded_gloss_dataset','guarded_state_text_dataset'))]; "
            "print(bad); assert not bad")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
