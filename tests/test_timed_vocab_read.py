"""The timed vocabulary read (signtranslator/generation/timed_vocabulary.py, scripts/timed_vocab_read.py, runpod/fleet/timed_vocab_read.sh,
reports/timed_vocab_rule.md, a DRAFT): the timing rule (density never rises, no official sign loses plan scale, never shorter), each form's
words and frames, the store's hygiene, the set's draw, the three cache parts of a draw, the reads copied only where a form's state is B+F+Vt's,
the per-draw control, the primary's non-inferiority and every guard, void and refusals, first read stands, mutants of the decision and
hygiene code, and the job. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import timed_vocab_read as X  # noqa: E402
import vocab_gate as G  # noqa: E402
from signtranslator.generation import timed_vocabulary as TV  # noqa: E402

JOB = ROOT / "runpod/fleet/timed_vocab_read.sh"
SOURCE = (ROOT / "scripts/timed_vocab_read.py").read_text()
LIBRARY = (ROOT / "signtranslator/generation/timed_vocabulary.py").read_text()
DECLARED = "a" * 64
PLACE = dict(gpu="NVIDIA L40S", python="3.12")
R20 = X.R20
VOCAB = {w: 1. for w in ("future", "must", "maybe", "go", "home", "house", "not", "should", "cook", "rice", "store", "eat", "big", "dog",
                         "three")}
V1 = dict(fix_targets=["future", "maybe", "not", "should", "three"], admitted={})
UNION = dict(fix_targets=["future", "maybe", "must", "not", "should", "three"])
OPTIONS = M.arm_options(V1, UNION)
TIMING = dict(sentence_seconds={"go": .3}, annotated={"not": .15}, ratio=.39, trimmed_over_annotated=2.9375, floor=.1668, ceiling=.4671,
              gap=.1668, default_seconds=.2336)
BUNDLE = dict(model=dict(timing=TIMING), plan_model=dict(timing=TIMING), duration=dict(intercept=-.083, slope=.3691))
RES = dict(r10=VOCAB, vocab=VOCAB, options=OPTIONS)


# ---- the timing rule --------------------------------------------------------------------------------------------------------------

def test_the_rule_keeps_density_and_plan_scale_and_never_shortens():
    rng = np.random.default_rng(0)
    for _ in range(4000):
        f0, n0 = int(rng.integers(12, 600)), int(rng.integers(0, 25))
        n = int(rng.integers(0, 30))
        w0 = float(rng.uniform(.1, 8.)) if n0 else 0.
        w = float(rng.uniform(.1, 9.)) if n else 0.
        f = TV.timed_frames(f0, n0, w0, n, w)
        assert f >= f0
        if n0 and n:
            assert n * f0 <= n0 * f                                         # density n / f never above n0 / f0
            assert f * w0 >= f0 * w * (1 - 1e-12)                           # frames per unit of plan weight never below the official
            assert f <= max(f0, -(-f0 * n // n0), int(np.ceil(f0 * w / w0)) + 1)   # and no longer than the larger of the two
        if n0 == 0 and n:
            assert TV.density(n, f) <= TV.EMPTY_DENSITY + 1e-9 or f == f0
    assert TV.timed_frames(100, 5, 2., 7, 3., same=True) == 100 and TV.timed_frames(100, 5, 2., 0, 0.) == 100
    assert TV.timed_frames(100, 4, 2., 5, 2.) == 125 and TV.timed_frames(100, 4, 2., 5, 3.) == 150 and TV.timed_frames(100, 4, 2., 4, 1.) == 100
    assert TV.timed_frames(12, 0, 0., 1, .5) == max(12, int(np.ceil(24 / TV.EMPTY_DENSITY)))
    assert TV.timed_frames(101, 3, 1., 4, 1.) == 135                      # ceil(404 / 3) exactly in integers
    for bad in ((0, 1, 1., 1, 1.), (10, -1, 1., 1, 1.), (10, 2, 0., 3, 1.)):
        with pytest.raises(ValueError):
            TV.timed_frames(*bad)


def test_a_planned_frame_count_is_rendered_exactly():
    from signtranslator.generation.compositional_grammar import fitted_plan
    for f in list(range(1, 3000)) + [9999, 24001]:
        assert TV.official_frames(f / TV.FPS) == f
    for f in (17, 50, 333):
        assert fitted_plan([.3, .2, .4], .714, f / TV.FPS)["frames"] == f
    assert TV.body_weight([.3, .5], .714) == pytest.approx(.8 + .714 * .4) and TV.body_weight([], .7) == 0.


def test_the_empty_density_is_the_derivations_and_the_rule_states_it():
    assert TV.EMPTY_DENSITY == X.EMPTY_DENSITY == 1.2824
    assert "1.2824" in X.RULE.read_text() and "1.2824" in LIBRARY


# ---- each form's words and frames ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,official,vt,longer", [
    ("I don't eat rice.", ["eat", "rice"], ["not", "eat", "rice"], True),
    ("The big dog.", ["big", "dog"], ["big", "dog"], False),
    ("I have 3 dogs at home.", ["dog", "home"], ["three", "dog", "home"], True),
    ("Don't.", [], ["not"], True),
])
def test_each_forms_words_and_frames(text, official, vt, longer):
    r = X.timing_record(text, RES, BUNDLE)
    f = r["forms"]
    assert f["B"]["words"] == official and f["B+F+Vt"]["words"] == f["B+F+V"]["words"] == vt
    from signtranslator.generation.compositional import normalise
    assert f["B"]["frames"] == f["B+F+V"]["frames"] == r["official"]["frames"] == TV.official_frames(max(.5, -.083 + .3691 * len(normalise(text))))
    assert (f["B+F+Vt"]["frames"] > f["B"]["frames"]) is longer and X.check_timing(r) == []


def test_modality_is_timed_against_the_official_words_too():
    r = X.timing_record("I will go home.", RES, BUNDLE)
    f = r["forms"]
    assert f["B+F+Vt"]["frames"] == f["B"]["frames"] and f["B+F+Vt+M"]["words"] == ["future", "go", "home"]
    assert f["B+F+Vt+M"]["frames"] > f["B"]["frames"] and X.check_timing(r) == []


def test_the_timing_check_names_every_breach():
    good = X.timing_record("I don't eat rice.", RES, BUNDLE)
    for change, needle in ((lambda r: r["forms"]["B+F+Vt"].__setitem__("frames", r["official"]["frames"]), "rule's frames"),
                           (lambda r: r["forms"]["B+F+Vt"].__setitem__("frames", r["forms"]["B+F+Vt"]["frames"] + 1), "rule's frames"),
                           (lambda r: r["forms"]["B+F+V"].__setitem__("frames", 99), "untimed form"),
                           (lambda r: r["forms"]["B+F+V"].__setitem__("words", ["eat", "rice", "not"]), "other words"),
                           (lambda r: (r["forms"]["B+F+V"].__setitem__("words", ["rice", "eat", "not"]),
                                       r["forms"]["B+F+Vt"].__setitem__("words", ["rice", "eat", "not"])), "kept in order"),
                           (lambda r: r["official"].__setitem__("n", 3), "official count"),
                           (lambda r: r["forms"]["B+F+Vt+M"].__setitem__("n", 2), "rule's frames")):
        bad = json.loads(json.dumps(good))
        change(bad)
        assert any(needle in m for m in X.check_timing(bad)), needle


def test_a_spelled_word_is_refused(monkeypatch):
    monkeypatch.setattr(M, "selection", lambda t, r10, o: ([], ["x"], ["a"]))
    with pytest.raises(SystemExit, match="spelling is off"):
        X.timing_record("x", RES, BUNDLE)


# ---- the rule file, the constants ------------------------------------------------------------------------------------------------

def test_the_committed_rule_is_a_draft_or_declared_and_a_read_checks_it(tmp_path):
    text = X.RULE.read_text()
    head = text[:4000]
    sha = hashlib.sha256(text.encode()).hexdigest()
    if "not yet declared" in head:
        assert "DRAFT" in head and X.declared_time() is None
        with pytest.raises(SystemExit):
            X.check_declared(sha)
    else:
        assert "draft" not in head.lower() and X.declared_time() is not None and X.check_declared(sha) == sha
    with pytest.raises(SystemExit, match="TV_DECLARED"):
        X.check_declared(None)
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n**Declared 2026-12-24 03:00 UTC**\n")
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha and X.declared_time(rule) == "2026-12-24 03:00 UTC"


def test_the_rule_names_its_figures_and_pins():
    text = X.RULE.read_text()
    for figure in (X.SET_SHA, M.SET_SHA, "−0.015 nats", "−0.50", "−0.02", "10,000", "201–232", "800", "23,333", "e7e1559b", "6a1dcc80",
                   "cbbde609", "d607ff8d", "1ddc043a", "353 entries", "2c7471d", "13ea125", "$1.09", "19:48 UTC", X.CHANGED_SHA, "−0.03 nats",
                   "451 sentences", "0.996", "0.026 nats", "GPU nondeterminism aside", "S8", "excludes the wrist floor", "1.289", "independent review", "522 videos", "B+F+Vt", "B+F+V",
                   "B+F+Vt+M", "1.236", "0.848", "18,289", "2,839", "1.533", "1.546", "1.621", "1.637", "max(", "duration-matched"):
        assert figure in text, figure
    assert (X.NI_MARGIN, X.SPECIFIC_MARGIN, X.BLEU_MARGIN, X.SPOT_FLOOR, X.ALPHA, X.BOOT) == (.015, .015, .5, -.02, .025, 10000)
    assert X.FORMS == ("B", "B+F+V", "B+F+Vt", "B+F+Vt+M", "B+F+t") and X.DECISION == ("B+F+Vt", "B") and X.TIMED == ("B+F+Vt", "B+F+Vt+M")
    assert (X.SET_SENTENCES, X.CHANGED_SENTENCES, X.PER_VIDEO, X.MIN_TOKENS, X.MAX_TOKENS) == (800, 370, 2, 3, 40)
    assert X.CHANGED_MARGIN == .03 and X.STRATUM_FORMS["changed"] == ("B", "B+F+Vt", "B+F+t") and X.STRATUM_FORMS["natural"] == X.FORMS
    assert "byte-identical input" not in text


def test_draws_are_the_stacked_reads_and_five_pods_partition_them():
    assert X.DRAWS == S.DRAWS == M.DRAWS and sorted(sum(map(list, X.PODS.values()), [])) == list(X.DRAWS)
    assert len(X.PODS) == 5 and [len(d) for d in X.PODS.values()] == [7, 7, 6, 6, 6] and X.SMOKE_DRAW in X.DRAWS
    assert X.CACHE_PARTS == ("stacked", "extra") and all((ROOT / f).exists() for f in X.SAMPLING_PATH)


def test_the_pins_are_the_modality_reads_set_and_extra_list():
    assert X.MODALITY_SET == (f"{M.PREFIX}/inputs/fresh-set.json", "e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0")
    assert not hasattr(X, "MODALITY_EXTRA") and X.STACKED_ENTRIES == M.STACKED_ENTRIES and X.OPENASL == M.OPENASL
    assert X.PREFIX.endswith("round20/timed-vocab-read") and X.SET_SALT != M.SET_SALT and len(X.SET_SHA) == 64


# ---- hygiene: what the read may open ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    f"{R20}/stacked-read/verdict.json", f"{R20}/stacked-read/draws/draw201/run-draw201.json", f"{R20}/stacked-read/consensus/group1.json",
    f"{R20}/stacked-read/logs/x.log", f"{R20}/stacked-read/caches/draw233/index.json", f"{R20}/stacked-read/caches/draw201/shard-0-of-4.json",
    f"{R20}/modality-read/verdict.json", f"{R20}/modality-read/draws/draw201/run-draw201.json", f"{R20}/modality-read/inputs/plan.json",
    f"{R20}/modality-read/inputs/entries.json", f"{R20}/modality-read/logs/x.log", f"{R20}/modality-read/partial/r/draw201/run-draw201.json",
    f"{R20}/modality-read/smoke/r/plan.json", f"{R20}/modality-read/caches/draw199/index.json", f"{R20}/modality-read/caches/draw201/shard-0-of-4.json",
    f"{R20}/modality-read/caches/draw201/index.json", f"{R20}/modality-read/caches/draw232/states/ab-s3.npz", f"{R20}/modality-read/inputs/extra.json",
    f"{R20}/reserve.json", "acquisition/x/reserve/y.json", f"{R20}/phase-b/verdict.json", f"{R20}/w5-variants/w5-verdict.json",
    f"{R20}/vocab-gate/runs/r/shards/run-shard-0.json", "acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/devtest_1000_0.MOV",
])
def test_the_store_refuses_every_outcome_and_held_back_key(key):
    assert not X.allowed(key)


@pytest.mark.parametrize("key", [
    f"{R20}/stacked-read/caches/draw201/index.json", f"{R20}/stacked-read/caches/draw232/states/ab-s3.npz", X.STACKED_ENTRIES[0], S.SET_KEY,
    X.MODALITY_SET[0], M.GATE_V1[0], M.GATE_V2[0], G.D20[0], M.C20[0], G.RATER_EXPORT[0], f"{X.PREFIX}/draws/draw201/control.json",
    M.FLORES_DEVTEST[0], G.R10[0], X.OPENASL[0], "training-runs/sign-recognizer-v2/run.json", S.A10_SHARD[0], S.A10_CACHE[0],
])
def test_the_store_allows_the_reads_inputs(key):
    assert X.allowed(key)


def test_the_guarded_store_refuses_reads_and_writes_outside(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    inner.put(f"{R20}/modality-read/verdict.json", b"{}")
    store = X.Store(inner)
    for fn in (lambda: store.get(f"{R20}/modality-read/verdict.json"), lambda: store.exists(f"{R20}/modality-read/verdict.json"),
               lambda: store.list(f"{R20}/modality-read/draws/"), lambda: store.put(f"{R20}/modality-read/x.json", b"{}"),
               lambda: store.put(G.GATE_KEY, b"{}"), lambda: store.put(f"{M.PREFIX}/caches/draw201/index.json", b"{}")):
        with pytest.raises(SystemExit):
            fn()
    store.put(f"{X.PREFIX}/inputs/x.json", b"1")
    assert store.get(f"{X.PREFIX}/inputs/x.json") == b"1"
    with pytest.raises(SystemExit):
        store.list(f"{R20}/modality-read/caches/draw201/")


# ---- the set -----------------------------------------------------------------------------------------------------------------------

def oasl(vid, yid, text, split="train"):
    return {"vid": vid, "yid": yid, "raw-text": text, "split": split}


def test_eligibility_excludes_the_modality_set_every_named_text_and_video():
    from round20_lib import text_key
    rows = [oasl("va", "ya", "I will go home."), oasl("vb", "yb", "The modal one went home."), oasl("vc", "YT", "We will go home now."),
            oasl("vd", "yd", "I will go home."), oasl("ve", "ye", "Hi."), oasl("vf", "yf", ""), oasl("vg", "yg", "Will the d20 go home?"),
            oasl("vh", "yh", "We eat rice at home.")]
    texts = {"modality-set": {text_key("The modal one went home.")}, "d20": {text_key("Will the d20 go home?")}}
    out, counts = X.eligible(rows, texts, {"YT"})
    assert [r["vid"] for r in out] == ["va", "vh"]
    assert counts["video_excluded"] == 1 and counts["duplicate"] == 1 and counts["length"] == 1 and counts["empty"] == 1
    assert counts["excluded_text"] == 2 and counts["by_source"] == {"modality-set": 1, "d20": 1} and counts["pool"] == 2


def test_the_exclusions_add_the_modality_sets_600_texts(monkeypatch):
    monkeypatch.setattr(M, "exclusions", lambda store: ({"d20": {"x"}}, {"Y"}))
    body = dict(records=[dict(text=f"sentence number {i}") for i in range(600)])
    monkeypatch.setattr(G, "pinned", lambda store, pin: json.dumps(body).encode() if pin == X.MODALITY_SET else b"")
    texts, videos = X.exclusions(None)
    assert len(texts["modality-set"]) == 600 and videos == {"Y"} and texts["d20"] == {"x"}
    body["records"] = body["records"][:599]
    with pytest.raises(SystemExit, match="not 600"):
        X.exclusions(None)


def test_the_set_is_hashed_order_capped_per_video_and_refuses_when_short():
    rows = [oasl(f"v{i}", f"y{i % 7}", f"text {i}") for i in range(60)]
    got = X.draw_set(rows, n=10, per_video=2)
    assert len(got) == 10 and max(sum(r["yid"] == y for r in got) for y in {r["yid"] for r in got}) <= 2
    keys = [hashlib.sha256(f"{X.SET_SALT}|{r['vid']}".encode()).hexdigest() for r in got]
    assert keys == sorted(keys)
    assert [r["vid"] for r in X.draw_set(rows, n=10, per_video=2, salt="modality-read")] != [r["vid"] for r in got]
    with pytest.raises(SystemExit, match="per-video cap"):
        X.draw_set(rows, n=15, per_video=2)


# ---- entries, cache parts --------------------------------------------------------------------------------------------------------

RECORDS = [dict(id=f"s{i}", text=t, video=f"y{i // 2}", stratum="natural")
           for i, t in enumerate(["I don't eat rice.", "The big dog.", "I will go home.", "I have 3 dogs at home.", "We don't cook.",
                                  "We eat rice at home."] * 5)]
CHANGED = [dict(id=f"c{i}", text=t, video=f"z{i // 2}", stratum="changed")
           for i, t in enumerate(["You don't go home.", "I have 3 big dogs.", "We don't eat.", "They don't cook rice."] * 3)]
ALL = RECORDS + CHANGED
S_N, C_N = len(RECORDS), len(CHANGED)


def entries_for(records, cached=None):
    payload, extra = X.entries_payload(records, RES, BUNDLE, cached if cached is not None else {"stacked": {"go": 1., "home": 1.}}, smoke=False)
    return dict(payload, _sha256="E"), extra


def test_entries_list_every_form_and_the_extra_only_what_the_stored_caches_lack():
    payload, extra = entries_for(RECORDS[:6])
    assert set(payload["entries"]) == {"not", "eat", "rice", "big", "dog", "go", "home", "future", "three", "cook"}
    assert set(extra["entries"]) == set(payload["entries"]) - {"go", "home"} and payload["empty_density"] == TV.EMPTY_DENSITY
    assert [s["id"] for s in payload["sentences"]] == [r["id"] for r in RECORDS[:6]] and all(X.check_timing(s) == [] for s in payload["sentences"])
    assert payload["changed_sha256"] == X.CHANGED_SHA and {s["stratum"] for s in payload["sentences"]} == {"natural"}
    with pytest.raises(SystemExit, match="other seconds"):
        entries_for(RECORDS[:6], {"stacked": {"go": 2.}})
    p2, _ = entries_for([dict(id="c", text="I will go home.", stratum="changed")], {"stacked": {}})
    assert "future" not in p2["entries"]                               # a changed-stratum sentence signs only B, B+F+Vt and B+F+t


def cache(entries, draw=201, samples=16, **kw):
    settings = dict(mix_key=G.R10[0], mix_sha256=G.R10[1], checkpoint_key=G.W14B[0], generator_mix_sha256=G.R14B[1],
                    recognizer_run="sign-recognizer-v3d", guidance=1.5, part_temperature=dict(body=1.1), draw=draw, samples=samples)
    settings.update(kw)
    return dict(settings=settings, entries=[dict(entry=e) for e in entries])


def test_a_draws_two_cache_parts_must_share_the_official_recipe_and_split_the_entries():
    parts = dict(stacked=cache(["go", "home"]), extra=cache(["future"]))
    assert X.cache_misses(parts, 201, ["go", "home", "future"]) == []
    assert X.cache_misses(dict(parts, extra=cache(["future"], samples=4)), 201, ["future"], smoke=True) == []
    for part, bad, needed in (("extra", cache(["future"], draw=202), ["future"]), ("stacked", cache(["go"], guidance=2.), ["go"]),
                              ("extra", cache(["future"], no_decoder_gains=True), ["future"]), ("extra", cache(["go"]), ["go"]),
                              ("stacked", cache(["go"], samples=8), ["go"]), ("extra", cache(["future"]), ["future", "rice"])):
        assert X.cache_misses(dict(parts, **{part: bad}), 201, needed), (part, bad)
    assert X.cache_misses(dict(stacked=parts["stacked"]), 201, ["go"])


def stacked_index(draw=201, n=X.STACKED_ENTRY_COUNT, **kw):
    c = cache([f"e{i}" for i in range(n)], draw=draw, entries_file=X.STACKED_ENTRIES[1])
    c["settings"].update(kw)
    for r in c["entries"]:
        r["chosen"] = {"4": {}, "8": {}, "16": {}}
    return c


def test_a_reused_stacked_cache_must_be_complete_and_the_stacked_reads():
    assert X.stacked_complete(stacked_index(), 201) == []
    assert X.stacked_complete(stacked_index(), 202)
    assert X.stacked_complete(stacked_index(n=793), 201)
    assert X.stacked_complete(stacked_index(entries_file="0" * 64), 201)
    assert X.stacked_complete(stacked_index(samples=8), 201)
    bad = stacked_index()
    del bad["entries"][5]["chosen"]["16"]
    assert X.stacked_complete(bad, 201)


def test_the_plan_waits_for_every_complete_stacked_cache_and_ignores_the_modality_reads(tmp_path):
    store = store_at(tmp_path)
    store._store.put(f"{S.PREFIX}/caches/draw201/index.json", b"{}")
    with pytest.raises(SystemExit, match="not the stacked read's"):
        X.stored_caches(store, [201])
    body = json.dumps(stacked_index()).encode()
    store._store.put(f"{S.PREFIX}/caches/draw201/index.json", body)
    assert X.stored_caches(store, [201]) == {"201": dict(stacked=hashlib.sha256(body).hexdigest())}
    store._store.put(f"{M.PREFIX}/caches/draw202/index.json", body)
    with pytest.raises(SystemExit, match="plan waits"):
        X.stored_caches(store, [201, 202])


def pinned_tree(root: Path) -> Path:
    """The sampling path as it stood at 13ea125 (the pinned commit). The read finished on 2026-12-24; later training-only changes
    to motion_rvq.py (clean retrain stage 1b, opt-in) make the working tree differ, so its plan now refuses, as designed."""
    for f in X.SAMPLING_SHA:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(subprocess.run(["git", "show", f"13ea125:{f}"], cwd=ROOT, capture_output=True, check=True).stdout)
    return root


def test_the_sampling_path_is_pinned_and_a_change_refuses_the_plan(tmp_path):
    assert len(X.SAMPLING_SHA) == 7 and set(X.sampling_path_misses()) <= {"signtranslator/generation/motion_rvq.py"}
    pinned_tree(tmp_path)
    assert X.sampling_path_misses(tmp_path) == []
    (tmp_path / "signtranslator/generation/rerank.py").write_bytes(b"# changed\n")
    assert X.sampling_path_misses(tmp_path) == ["signtranslator/generation/rerank.py"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "sampling_path_misses", lambda root=None: ["scripts/round20_word_cache.py"])
        with pytest.raises(SystemExit, match="reuse does not hold"):
            X.make_plan(None)


# ---- the changed stratum -----------------------------------------------------------------------------------------------------------

def test_the_changed_stratum_avoids_the_natural_set_and_takes_its_videos_last():
    natural = [oasl("n1", "Y1", "a"), oasl("n2", "Y2", "b")]
    rows = natural + [oasl(f"v{i}", f"Y{1 + i % 4}", f"t{i}") for i in range(40)]
    changes = lambda t: int(t[1:]) % 3 != 0                                   # noqa: E731
    out, counts = X.draw_changed(rows, natural, changes, n=6, per_video=2)
    assert len(out) == 6 and not {r["vid"] for r in out} & {"n1", "n2"} and counts["in_natural_set"] >= 0
    assert all(changes(r["raw-text"]) for r in out) and max(sum(r["yid"] == y for r in out) for y in {r["yid"] for r in out}) <= 2
    assert [r["yid"] in {"Y1", "Y2"} for r in out] == sorted(r["yid"] in {"Y1", "Y2"} for r in out)    # disjoint videos first
    assert counts["from_natural_videos"] == sum(r["yid"] in {"Y1", "Y2"} for r in out) == 2
    with pytest.raises(SystemExit, match="changed sentences"):
        X.draw_changed(rows, natural, changes, n=9, per_video=2)


def test_v_changes_reads_the_two_selections():
    assert X.v_changes("I don't eat rice.", RES) and not X.v_changes("The big dog.", RES) and not X.v_changes("I will go home.", RES)


# ---- reads: copied only where the state is B+F+Vt's ------------------------------------------------------------------------------

def test_reads_are_planned_only_where_a_form_differs_from_the_timed_form():
    entries, _ = entries_for(RECORDS[:6] + CHANGED[:2])
    todo = X.read_plan(entries["sentences"])
    assert todo["B"] == todo["B+F+Vt"] == list(range(8))
    assert todo["B+F+V"] == [0, 3, 4]                                  # V lengthened: don't, 3, don't (natural only)
    assert todo["B+F+Vt+M"] == [2]                                     # will go home: modality adds FUTURE
    assert todo["B+F+t"] == [0, 3, 4, 6, 7]                            # timing without V's words: wherever V lengthens, both strata
    reads = {f: [dict(own=float(i), f=f) if i in todo[f] else None for i in range(8)] for f in X.FORMS}
    full = X.fill_copies(reads, todo, entries["sentences"])
    assert full["B+F+V"][1] == dict(own=1., f="B+F+Vt", copied_from="B+F+Vt") and full["B+F+V"][0] == dict(own=0., f="B+F+V")
    assert all("copied_from" not in x for f in ("B", "B+F+Vt") for x in full[f])
    assert full["B+F+V"][6] is None and full["B+F+Vt+M"][7] is None and full["B+F+t"][6] == dict(own=6., f="B+F+t")


# ---- composition and reading, with fakes (no GPU, no store) ------------------------------------------------------------------------

class FakeState:
    def __init__(self, words, frames, filtered=False):
        self.words, self.timestamps, self.filtered = list(words), list(range(frames)), filtered


def fake_composition(mp, calls, mod=None):
    import signtranslator.generation.composition_v2 as CV2

    def compose_at(b, res, states, words, frames, *, margin, sample_id):
        calls.append((tuple(words), frames))
        return FakeState(words, frames), dict(frames=frames, fit="fitted")
    mp.setattr(mod or X, "compose_at", compose_at)
    mp.setattr(CV2, "finger_filter_state", lambda st, hz, order: FakeState(st.words, len(st.timestamps), True))
    mp.setattr(S, "blank_of", lambda template, frames: FakeState([], frames))


def test_compose_forms_shares_identical_states_and_skips_the_strata_forms(monkeypatch):
    entries, _ = entries_for(RECORDS[:6] + CHANGED[:2])
    calls = []
    fake_composition(monkeypatch, calls)
    out, rec = X.compose_forms(BUNDLE, RES, {}, entries["sentences"], plan_for(), None)
    s1 = entries["sentences"][1]                                       # unchanged: B+F+V, B+F+Vt, B+F+Vt+M and B+F+t are one state
    assert out["B+F+V"][1] is out["B+F+Vt"][1] is out["B+F+Vt+M"][1] is out["B+F+t"][1] and out["B"][1] is not out["B+F+Vt"][1]
    assert out["B+F+Vt"][1].filtered and not out["B"][1].filtered and len(out["B"][1].timestamps) == s1["official"]["frames"]
    s0 = entries["sentences"][0]
    assert len(out["B+F+Vt"][0].timestamps) == s0["forms"]["B+F+Vt"]["frames"] > s0["official"]["frames"]
    assert out["B+F+t"][0].words == s0["forms"]["B"]["words"] and len(out["B+F+t"][0].timestamps) == s0["forms"]["B+F+Vt"]["frames"]
    assert out["B+F+V"][6] is None and rec["B+F+Vt+M"][7] is None and out["B+F+t"][7] is not None
    assert (tuple(s0["forms"]["B+F+Vt"]["words"]), s0["forms"]["B+F+Vt"]["frames"]) in calls


def fake_reader(mp, seen):
    import round15_compose_eval as CE
    import score_back_translation as SBT
    import sentence_word_spotting as sws
    import validate_sign_recognizer as vsr
    import evaluate_text_to_motion as ETM

    class T:
        def to(self, device):
            return self

    def ll(translator, kind, states, texts):
        seen.append([len(s.timestamps) for s in states])
        return [dict(per_token=-len(s.timestamps) / 100 - (.5 if not s.words else 0.), tokens=5) for s in states]
    mp.setattr(SBT, "load_translator", lambda store, kp, mix: (T(), "t5"))
    mp.setattr(SBT, "translate", lambda translator, kind, states: [f"h{len(s.timestamps)}" for s in states])
    mp.setattr(SBT, "reference_log_likelihood", ll)
    mp.setattr(vsr, "load_model", lambda store, run, device: (None, ["GO"], None))
    mp.setattr(sws, "sentence_labels", lambda text, labels: ["GO"])
    mp.setattr(sws, "window_predictions", lambda *a, **k: None)
    mp.setattr(sws, "score_form", lambda preds, words, index: [dict(recall=.5)])
    mp.setattr(ETM, "at_rate", lambda st, fps: st)
    mp.setattr(CE, "span_readings", lambda st: {"raw": {"pooled": len(st.timestamps) / 100}})


class JsonStore:
    def get(self, key):
        return json.dumps(dict(checkpoint_key="k")).encode()


def test_read_subsets_reads_only_the_listed_sentences_with_each_forms_own_blank(monkeypatch):
    entries, _ = entries_for(RECORDS[:6] + CHANGED[:2])
    fake_composition(monkeypatch, [])
    seen = []
    fake_reader(monkeypatch, seen)
    forms, _ = X.compose_forms(BUNDLE, RES, {}, entries["sentences"], plan_for(), None)
    todo = X.read_plan(entries["sentences"])
    texts = [r["text"] for r in RECORDS[:6] + CHANGED[:2]]
    out = X.read_subsets(JsonStore(), forms, todo, texts, "cpu", None)
    for f in X.FORMS:
        assert [i for i, x in enumerate(out[f]) if x is not None] == todo[f]
    s0 = entries["sentences"][0]
    t0, b0 = s0["forms"]["B+F+Vt"]["frames"], s0["official"]["frames"]
    assert out["B+F+Vt"][0]["frames"] == t0 and out["B"][0]["frames"] == b0 != t0
    assert out["B+F+Vt"][0]["blank_own"] == pytest.approx(-t0 / 100 - .5) and out["B"][0]["blank_own"] == pytest.approx(-b0 / 100 - .5)
    assert out["B+F+t"][0]["blank_own"] == out["B+F+Vt"][0]["blank_own"]  # the same length, the same blank
    assert out["B+F+Vt"][0]["wrist"] == {"raw": {"pooled": t0 / 100}} and out["B+F+Vt"][0]["hypothesis"] == f"h{t0}"


def test_run_draw_composes_reads_and_passes_its_own_control(tmp_path, monkeypatch):
    records = RECORDS[:6] + CHANGED[:2]
    entries, extra = entries_for(records)
    calls, seen = [], []
    fake_composition(monkeypatch, calls)
    fake_reader(monkeypatch, seen)
    plan = dict(plan_for(), set_sha256=X.SET_SHA)
    pf, ef = tmp_path / "plan.json", tmp_path / "entries.json"
    pf.write_text(json.dumps(plan))
    ef.write_text(json.dumps({k: v for k, v in entries.items() if k != "_sha256"}))
    idx = {"stacked": cache(["go", "home"], entries_file=X.STACKED_ENTRIES[1]), "extra": cache(sorted(extra["entries"]))}
    monkeypatch.setattr(X, "open_store", lambda spec: JsonStore())
    monkeypatch.setattr(X, "resources", lambda store: dict(RES, manifest={}))
    monkeypatch.setattr(S, "bundle", lambda store, res: BUNDLE)
    monkeypatch.setattr(X, "load_records", lambda store: records)
    monkeypatch.setattr(S, "load_cache_states", lambda store, key, sha: ({}, idx["stacked" if key.startswith(S.PREFIX) else "extra"]))
    monkeypatch.setattr(S, "blank_template", lambda store, manifest: None)
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    out = tmp_path / "out"
    extra_key = f"{X.PREFIX}/caches/draw201/index.json"
    args = types.SimpleNamespace(store="x", plan=str(pf), entries=str(ef), draw=201, extra_cache_key=extra_key, extra_cache_sha256="x",
                                 output_dir=str(out), device="cpu", smoke=False)
    assert X.run_draw(args) == 0
    shard = json.loads((out / "run-draw201.json").read_text())
    s0 = entries["sentences"][0]
    assert shard["rows"][0]["forms"]["B+F+Vt"]["frames"] == s0["forms"]["B+F+Vt"]["frames"] and shard["rows"][6]["stratum"] == "changed"
    assert sorted(shard["rows"][6]["forms"]) == sorted(X.STRATUM_FORMS["changed"]) and shard["rows"][1]["forms"]["B+F+V"]["copied_from"]
    assert any(s0["forms"]["B+F+Vt"]["frames"] in batch for batch in seen)          # the timed frames reach the reader
    p2 = dict(plan, _sha256=hashlib.sha256(pf.read_bytes()).hexdigest())
    e2 = dict(json.loads(ef.read_text()), _sha256=hashlib.sha256(ef.read_bytes()).hexdigest())
    assert X.control_rows(shard, p2, e2, draw=201) == []
    shard["caches"]["extra"]["key"] = f"{X.PREFIX}/caches/draw202/index.json"
    assert any("caches/draw<K>" in m for m in X.control_rows(shard, p2, e2, draw=201))


# ---- the control ---------------------------------------------------------------------------------------------------------------

def plan_for():
    return dict(kind="timed-vocab-read-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"], finger=[5.0, 4],
                forms=list(X.FORMS), caches={str(k): dict(stacked=f"{k:064d}"[-64:]) for k in X.DRAWS},
                draws=list(X.DRAWS), _sha256="P")


def shard_for(k, entries, plan, **kw):
    rows = []
    todo = X.read_plan(entries["sentences"])
    for i, s in enumerate(entries["sentences"]):
        t = dict(own=.3, deranged=.2, blank_own=.2, tokens=10, hypothesis="h", recall=.5, recall_mismatched=.1, wrist={})
        forms = {}
        for f in X.STRATUM_FORMS[s["stratum"]]:
            x = dict(t, frames=s["forms"][f]["frames"], words=s["forms"][f]["words"], fit="fitted")
            if i not in todo[f]:
                x["copied_from"] = "B+F+Vt"
            forms[f] = x
        rows.append(dict(id=s["id"], stratum=s["stratum"], forms=forms))
    c = cache([], draw=k)["settings"]
    caches = dict(stacked=dict(draw=k, samples=16, recipe=c, sha256=plan["caches"][str(k)]["stacked"]),
                  extra=dict(draw=k, samples=16, recipe=c, sha256="x", key=f"{X.PREFIX}/caches/draw{k}/index.json",
                             entries_listed=G.canonical_sha256(sorted(entries["extra"]))))
    out = dict(plan_sha256="P", entries_sha256="E", forms=list(X.FORMS), draw=k, set_sha256=X.SET_SHA, rows=rows, caches=caches)
    out.update(kw)
    return out


def control_entries():
    entries, _ = entries_for(RECORDS[:6] + CHANGED[:2])
    return entries


def test_the_control_checks_structure_only():
    plan, entries = plan_for(), control_entries()
    good = shard_for(201, entries, plan)
    assert X.control_rows(good, plan, entries, draw=201) == []
    for change, needle in (
            (lambda b: b["rows"][0]["forms"]["B+F+Vt"].__setitem__("words", ["eat", "rice"]), "other words"),
            (lambda b: b["rows"][0]["forms"]["B+F+Vt"].__setitem__("frames", 33), "entries list's frames"),
            (lambda b: b["rows"][2]["forms"]["B"].__setitem__("blank_own", None), "likelihood"),
            (lambda b: b["caches"]["extra"].__setitem__("draw", 202), "extra cache"),
            (lambda b: b["caches"]["extra"].__setitem__("key", f"{X.PREFIX}/smoke/x/index.json"), "caches/draw<K>"),
            (lambda b: b["caches"]["extra"].__setitem__("entries_listed", "0" * 64), "exactly the entries list's extra"),
            (lambda b: b["caches"]["stacked"].__setitem__("sha256", "0" * 64), "stacked cache is not the plan's"),
            (lambda b: b["caches"]["stacked"].__setitem__("samples", 4), "stacked cache"),
            (lambda b: b.__setitem__("rows", b["rows"][::-1]), "in order"),
            (lambda b: b["rows"][1]["forms"]["B+F+V"].pop("copied_from"), "copied where"),
            (lambda b: b["rows"][0]["forms"]["B+F+V"].__setitem__("copied_from", "B+F+Vt"), "copied where"),
            (lambda b: b["rows"][1]["forms"]["B+F+V"].__setitem__("own", .9), "copied reads"),
            (lambda b: b["rows"][1]["forms"]["B"].__setitem__("copied_from", "B+F+Vt"), "copied where"),
            (lambda b: b["rows"][6]["forms"].__setitem__("B+F+V", dict(b["rows"][6]["forms"]["B"])), "stratum's forms"),
            (lambda b: b["rows"][6].__setitem__("stratum", "natural"), "stratum's forms"),
            (lambda b: b["rows"][0]["forms"]["B+F+t"].__setitem__("frames", 40), "entries list's frames")):
        bad = json.loads(json.dumps(good))
        change(bad)
        assert any(needle in m for m in X.control_rows(bad, plan, entries, draw=201)), needle
    assert X.control_rows(dict(good, set_sha256="other"), plan, entries, draw=201)
    assert X.control_rows(good, plan, dict(entries, changed_sha256="other"), draw=201)
    assert X.control_rows(good, plan, entries, draw=233)
    assert X.control_rows(good, plan, dict(entries, empty_density=1.3), draw=201)
    e2 = json.loads(json.dumps(entries))
    e2["sentences"][0]["forms"]["B+F+Vt"]["frames"] = e2["sentences"][0]["official"]["frames"]
    sh = json.loads(json.dumps(good))
    sh["rows"][0]["forms"]["B+F+Vt"]["frames"] = e2["sentences"][0]["official"]["frames"]
    assert any("rule's frames" in m for m in X.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201))


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

WRIST_SPAN = {"raw": {"pooled": 1.2, "left": 1.2, "right": 1.2}, "3hz": {"pooled": 1., "left": 1., "right": 1.}}


def v_changed(i, r):
    return r["stratum"] == "changed" or i % 5 == 0


def draws(delta=0., spot=0., spot_both=0., spec=0., bleu_bad=False, wrist=0., blank_extra=0., seed=0, alternate=None, frames_at=None,
          changed_delta=0., records=None):
    """{draw: shard}: B+F+Vt (and every arm) shifted by ``delta`` over B on natural sentences, by ``changed_delta`` more on the changed
    stratum; its wrist readings by ``wrist``. V changes every changed-stratum sentence and every fifth natural one."""
    rng = np.random.default_rng(seed)
    records = records or ALL
    out = {}
    for j, k in enumerate(X.DRAWS):
        rows = []
        dk = rng.normal() * .004
        shift = delta if alternate is None else alternate[j % 2]
        for i, r in enumerate(records):
            base_own = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            ch = v_changed(i, r)
            fr = {}
            for f in X.STRATUM_FORMS[r["stratum"]]:
                t = f != "B"
                own = base_own + ((shift + (changed_delta if r["stratum"] == "changed" else 0.) + rng.normal() * .002) if t else 0.)
                words = ["go", "not"] if (ch and f not in ("B", "B+F+t")) else ["go"]
                fr[f] = dict(own=own, deranged=own - .1 - (spec if t else 0.), blank_own=.2 + (blank_extra if t else 0.), tokens=10,
                             frames=100 + i + (10 if (ch and f != "B" and f != "B+F+V" and i != 10) else 0),   # 10: empty official, F0
                             recall=.5 + (spot + spot_both if t else 0.) + rng.normal() * .01, recall_mismatched=.1 + (spot_both if t else 0.),
                             wrist={rate: {side: v + (wrist if t else 0.) for side, v in sides.items()} for rate, sides in WRIST_SPAN.items()},
                             hypothesis="zzz qqq" if (t and bleu_bad) else " ".join(r["text"].split()[:4]), words=words)
            rows.append(dict(id=r["id"], stratum=r["stratum"], forms=fr))
        if frames_at == k:
            rows[2]["forms"]["B+F+Vt"]["frames"] = 999
        out[k] = dict(kind="timed-vocab-read-draw", draw=k, smoke=False, rows=rows, plan_sha256="P", entries_sha256="E",
                      caches=dict(extra=dict(entries_file="X")))
    return out


def controls(shards, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, plan_sha256="P"), **kw) for k in shards}


def decide(mod=None, boot=200, shards=None, ctl=None, n_natural=None, extra_keys=None, **kw):
    mod = mod or X
    shards = shards or draws(**kw)
    if extra_keys is not None:
        for k in shards:
            shards[k]["caches"]["extra"]["key"] = extra_keys[k]
    if ctl is None:
        ctl = controls(shards)
        for k in ctl:
            if extra_keys is not None:
                ctl[k]["extra_cache"] = extra_keys[k]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", S_N if n_natural is None else n_natural)
        mp.setattr(mod, "CHANGED_SENTENCES", C_N)
        return mod.verdict(plan_for(), shards, ctl, ALL, {}, declared=DECLARED, boot=boot, entries_sha256="E",
                           extra_sha256="X", extra_keys=extra_keys)


def test_non_inferiority_adopts_and_superiority_is_reported():
    o = decide(delta=-.005)
    assert not o["void"] and o["adopted"] and not o["primary"]["superior"] and o["primary"]["likelihood_margin"]["draws"] == 32
    assert o["primary"]["arm"] == "B+F+Vt" and o["primary"]["base"] == "B" and o["primary"]["sentences"] == S_N
    o = decide(delta=.05)
    assert o["adopted"] and o["primary"]["superior"] and o["headline"]["superiority_claimed"] and "superior" in o["outcome"]
    o = decide(delta=-.05)
    assert not o["adopted"] and not o["primary"]["checks"]["non_inferior"] and "fails" in o["outcome"]


@pytest.mark.parametrize("kw,check", [
    (dict(spot=-.06), "spotting_guard"), (dict(spec=-.05), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"), (dict(wrist=.5), "wrist_floor"),
    (dict(changed_delta=-.1), "changed_subset"),
])
def test_each_guard_alone_blocks_adoption(kw, check):
    o = decide(delta=.02, **kw)
    assert o["primary"]["checks"][check] is False and not o["adopted"]
    assert all(v for c, v in o["primary"]["checks"].items() if c != check)


def test_the_changed_subset_guard_reads_both_strata_and_the_pooled_primary_the_natural_set_only():
    o = decide(delta=0., changed_delta=-.1)
    sub = o["primary"]["changed_subset"]
    assert sub["sentences"] == C_N + S_N // 5 and o["changed_sentences"] == dict(natural=S_N // 5, stratum=C_N)
    assert sub["likelihood_margin"]["difference"] == pytest.approx(-.1 * C_N / (C_N + S_N // 5), abs=.01)
    assert o["primary"]["likelihood_margin"]["difference"] == pytest.approx(0., abs=.005) and o["primary"]["checks"]["non_inferior"]
    assert "raw_own" in sub and "raw_blank" in sub and "raw_own" in o["primary"] and "raw_blank" in o["primary"]
    assert decide(delta=0., changed_delta=-.02)["primary"]["checks"]["changed_subset"]


def test_a_v_changed_sentence_at_the_official_length_is_still_in_the_changed_subset():
    sh = draws()
    r10 = sh[201]["rows"][10]
    assert r10["forms"]["B+F+Vt"]["frames"] == r10["forms"]["B"]["frames"] and r10["forms"]["B+F+Vt"]["words"] != r10["forms"]["B"]["words"]
    _, changed = X.strata(sh)
    assert 10 in changed and len(changed) == C_N + S_N // 5


def test_swapped_stratum_labels_void_the_verdict():
    sh = draws()
    sh[214]["rows"][1]["stratum"], sh[214]["rows"][S_N]["stratum"] = "changed", "natural"
    sh[214]["rows"][1]["forms"], sh[214]["rows"][S_N]["forms"] = sh[214]["rows"][1]["forms"], sh[214]["rows"][S_N]["forms"]
    assert any("in their order" in r for r in decide(shards=sh)["void_reasons"])


def test_the_verdict_accepts_only_each_draws_accepted_extra_cache():
    sh = draws()
    keys = {k: f"{X.PREFIX}/caches/draw{k}-r1/index.json" if k == 203 else f"{X.PREFIX}/caches/draw{k}/index.json" for k in sh}
    assert not decide(shards=sh, extra_keys=keys)["void"]
    sh = draws()
    c = controls(sh, extra_cache=None)
    for k in sh:
        c[k]["extra_cache"] = keys[k]
    c[203]["extra_cache"] = f"{X.PREFIX}/caches/draw203/index.json"
    for k in sh:
        sh[k]["caches"]["extra"]["key"] = keys[k]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", S_N)
        mp.setattr(X, "CHANGED_SENTENCES", C_N)
        o = X.verdict(plan_for(), sh, c, ALL, {}, declared=DECLARED, boot=100, entries_sha256="E", extra_sha256="X", extra_keys=keys)
    assert o["void"] and any("accepted" in r for r in o["void_reasons"])


def extra_folder_battery(mod) -> bool:
    """A build folder with sample files no stored shard names is skipped for the next retry folder; the lowest-n complete index is the one
    accepted; an unfinished build without orphans resumes in place."""
    import tempfile
    from signtranslator.data.text_motion_dataset import DirectoryStore
    with tempfile.TemporaryDirectory() as t:
        st = mod.Store(DirectoryStore(Path(t)))
        base = f"{mod.PREFIX}/caches/draw205"
        assert mod.extra_folder(st, 205) == (base, False) and mod.complete_extra(st, 205) is None
        st.put(f"{base}/states/a-s1.npz", b"a")
        st.put(f"{base}/shard-0-of-4.json", json.dumps(dict(rows=[dict(chosen={"16": dict(state_key=f"{base}/states/a-s1.npz")})])).encode())
        assert mod.orphans(st, base) == [] and mod.extra_folder(st, 205) == (base, False)
        st.put(f"{base}/states/b-s2.npz", b"b")                     # a sibling stopped after its samples, before its shard file
        assert mod.orphans(st, base) == [f"{base}/states/b-s2.npz"] and mod.extra_folder(st, 205) == (f"{base}-r1", False)
        st.put(f"{base}-r1/index.json", b"{}")
        assert mod.extra_folder(st, 205) == (f"{base}-r1", True) and mod.complete_extra(st, 205) == f"{base}-r1/index.json"
        st.put(f"{base}-r2/index.json", b"{}")
        assert mod.complete_extra(st, 205) == f"{base}-r1/index.json"
        st.put(f"{base}/index.json", b"{}")
        assert mod.complete_extra(st, 205) == f"{base}/index.json" and mod.extra_folder(st, 205) == (base, True)
    return True


def test_a_folder_with_orphan_samples_moves_the_build_to_a_retry_folder():
    assert extra_folder_battery(X)
    assert X.extra_folders(201)[:2] == [f"{X.PREFIX}/caches/draw201", f"{X.PREFIX}/caches/draw201-r1"] and len(X.extra_folders(201)) == 10
    assert X.allowed(f"{X.PREFIX}/caches/draw201-r1/states/x-s1.npz")


def test_the_control_accepts_only_the_lowest_complete_extra_cache_and_records_it(tmp_path, monkeypatch):
    plan, entries = plan_for(), control_entries()
    good = shard_for(201, entries, plan)
    retry = f"{X.PREFIX}/caches/draw201-r1/index.json"
    assert any("accepted cache" in m for m in X.control_rows(good, plan, entries, draw=201, extra_key=retry))
    sh = json.loads(json.dumps(good))
    sh["caches"]["extra"]["key"] = retry
    assert X.control_rows(sh, plan, entries, draw=201, extra_key=retry) == []
    from signtranslator.data.text_motion_dataset import DirectoryStore
    st = X.Store(DirectoryStore(tmp_path / "s"))
    st.put(retry, b"{}")
    monkeypatch.setattr(X, "open_store", lambda spec: st)
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    d = tmp_path / "d"
    d.mkdir()
    (d / "run-draw201.json").write_text(json.dumps(sh))
    pf, ef = tmp_path / "p.json", tmp_path / "e.json"
    pf.write_text(json.dumps({k: v for k, v in plan.items() if k != "_sha256"}))
    ef.write_text(json.dumps({k: v for k, v in entries.items() if k != "_sha256"}))
    sh2 = dict(sh, plan_sha256=hashlib.sha256(pf.read_bytes()).hexdigest(), entries_sha256=hashlib.sha256(ef.read_bytes()).hexdigest())
    (d / "run-draw201.json").write_text(json.dumps(sh2))
    args = types.SimpleNamespace(store="x", plan=str(pf), entries=str(ef), draw=201, dir=str(d), output_file=str(d / "control.json"), smoke=False,
                                 void_prefix=None)
    assert X.run_control(args) == 0
    assert json.loads((d / "control.json").read_text())["extra_cache"] == retry
    st.put(f"{X.PREFIX}/caches/draw201/index.json", b"{}")             # a lower complete index appears: the shard's is no longer accepted
    (d / "control.json").unlink()
    assert X.run_control(args) == 3


def read_strata_battery(mod) -> bool:
    import score_back_translation as SBT
    entries, _ = mod.entries_payload(RECORDS[:6] + CHANGED[:2], RES, BUNDLE, {"stacked": {}}, smoke=False)
    texts = [r["text"] for r in RECORDS[:6] + CHANGED[:2]]
    with pytest.MonkeyPatch.context() as mp:                             # the read itself takes its references within each stratum
        fake_composition(mp, [], mod)
        fake_reader(mp, [])
        seen_texts = []
        real = SBT.reference_log_likelihood
        mp.setattr(SBT, "reference_log_likelihood", lambda tr, kind, states, tx: (seen_texts.append(list(tx)), real(tr, kind, states, tx))[1])
        forms, _ = mod.compose_forms(BUNDLE, RES, {}, entries["sentences"], plan_for(), None)
        todo = mod.read_plan(entries["sentences"])
        mod.read_subsets(JsonStore(), forms, {f: (v if f == "B" else []) for f, v in todo.items()}, texts, "cpu", None,
                         [x["stratum"] for x in entries["sentences"]])
    assert set(seen_texts[1][6:]) <= set(texts[6:]) and set(seen_texts[1][:6]) <= set(texts[:6])
    perm, nxt = mod.stratum_maps(["natural"] * 5 + ["changed"] * 3)
    assert all(perm[i] < 5 and perm[i] != i and nxt[i] < 5 for i in range(5))
    assert all(perm[i] >= 5 and perm[i] != i and nxt[i] >= 5 for i in range(5, 8))
    from sentence_exposure_diagnostic import derangement
    p1, n1 = mod.stratum_maps(["natural"] * 6)
    assert list(p1) == list(derangement(6, 0)) and n1 == [1, 2, 3, 4, 5, 0]   # one stratum: read_forms's references
    return True


def test_mismatched_references_come_from_the_sentences_own_stratum(monkeypatch):
    assert read_strata_battery(X)
    entries, _ = entries_for(RECORDS[:6] + CHANGED[:2])
    fake_composition(monkeypatch, [])
    seen = []
    fake_reader(monkeypatch, seen)
    import score_back_translation as SBT
    texts_seen = []
    real = SBT.reference_log_likelihood
    monkeypatch.setattr(SBT, "reference_log_likelihood", lambda tr, kind, states, texts: (texts_seen.append(list(texts)), real(tr, kind, states, texts))[1])
    forms, _ = X.compose_forms(BUNDLE, RES, {}, entries["sentences"], plan_for(), None)
    todo = X.read_plan(entries["sentences"])
    texts = [r["text"] for r in RECORDS[:6] + CHANGED[:2]]
    X.read_subsets(JsonStore(), forms, {f: (v if f == "B" else []) for f, v in todo.items()}, texts, "cpu", None,
                   [s["stratum"] for s in entries["sentences"]])
    deranged = texts_seen[1]                                           # B's own, then its deranged references, block 0
    assert deranged[:6] != texts[:6] and set(deranged[:6]) <= set(texts[:6]) and set(deranged[6:]) <= set(texts[6:])


def test_spotting_is_own_recall_minus_mismatched_recall():
    o = decide(delta=.02, spot_both=-.1)                              # both recalls fall: more windows, no loss of the sentence's own words
    assert o["primary"]["checks"]["spotting_guard"] and o["primary"]["spotting"]["difference"] == pytest.approx(0., abs=.01)


def test_the_wrist_floor_reads_the_timed_form_against_the_official_one():
    import w5_variant_verdict as V
    natural, _ = X.strata(draws(wrist=.01))
    assert X.wrist_means(draws(wrist=.01), "B+F+Vt", natural)["raw"]["pooled"] == pytest.approx(1.21)
    o = decide(delta=.02, wrist=-.01)
    assert o["primary"]["checks"]["wrist_floor"] and o["primary"]["wrist"]["base"]["raw"]["pooled"] == pytest.approx(1.2)
    assert all(V.SPAN[r][s][0] <= WRIST_SPAN[r][s] <= V.SPAN[r][s][1] for r in V.SPAN for s in V.SPAN[r])


def test_the_margin_is_over_each_forms_own_blank():
    o = decide(delta=0., blank_extra=.1)
    assert o["primary"]["likelihood_margin"]["difference"] == pytest.approx(-.1, abs=.01) and not o["adopted"]
    assert o["primary"]["raw_blank"]["difference"] == pytest.approx(.1, abs=1e-6)


def test_the_bound_not_the_point_decides():
    o = decide(alternate=(.04, -.06), boot=400)
    lm = o["primary"]["likelihood_margin"]
    assert lm["difference"] > -.015 and not o["primary"]["checks"]["non_inferior"] and not o["adopted"]


def test_report_only_rows_and_the_density_read():
    o = decide(delta=.01)
    assert set(o["report_only"]) == {"B+F+V against B", "B+F+Vt against B+F+V", "B+F+Vt+M against B", "B+F+Vt+M against B+F+Vt",
                                     "changed: B+F+Vt against B+F+t (V's words at equal timing)",
                                     "changed: B+F+t against B (the timing and F, official words)"}
    assert all(r["report_only"] for k, r in o["report_only"].items() if not k.startswith("changed")) and not o["primary"]["report_only"]
    assert o["report_only"]["changed: B+F+t against B (the timing and F, official words)"]["sentences"] == C_N + S_N // 5
    d = o["density"]
    assert d["B+F+Vt"]["frames_mean"] > d["B"]["frames_mean"] and set(d) == set(X.FORMS) and "rising_share" in d["B+F+Vt"]
    assert set(o["headline"]["forms"]) == set(X.FORMS)


def test_void_reasons_and_refusals():
    sh = draws()
    c = controls(sh)
    c[210]["reproduced"] = False
    assert decide(shards=sh, ctl=c)["void"]
    sh2 = draws()
    sh2[207]["rows"][3]["forms"]["B+F+Vt"]["blank_own"] += .005
    o = decide(shards=sh2)
    assert o["void"] and any("environment" in r for r in o["void_reasons"]) and not o["adopted"]
    sh3 = draws()
    sh3[205]["smoke"] = True
    assert decide(shards=sh3)["void"]
    assert decide(shards=draws(), ctl=controls(draws(), plan_sha256="Q"))["void"]
    assert decide(shards=draws(frames_at=209))["void"]
    sh5 = draws()
    sh5[211]["rows"] = sh5[211]["rows"][1:] + sh5[211]["rows"][:1]
    assert any("in their order" in r for r in decide(shards=sh5)["void_reasons"])
    sh6 = draws()
    sh6[212]["entries_sha256"] = "F"
    assert any("entries list" in r for r in decide(shards=sh6)["void_reasons"])
    sh7 = draws()
    sh7[213]["caches"]["extra"]["entries_file"] = "Y"
    assert any("inputs/extra.json" in r for r in decide(shards=sh7)["void_reasons"])
    for kw in (dict(rule_sha256="b" * 64), dict(code_digest="c" * 64)):
        with pytest.raises(SystemExit):
            decide(shards=draws(), ctl=controls(draws(), **kw))
    sh4 = draws()
    del sh4[232]
    with pytest.raises(SystemExit, match="not final"):
        decide(shards=sh4)
    with pytest.raises(SystemExit, match="natural"):
        decide(n_natural=S_N + 1)


def test_the_verdict_refuses_another_bootstrap(monkeypatch):
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    with pytest.raises(SystemExit, match="10000"):
        X.run_verdict(types.SimpleNamespace(declared_sha=DECLARED, bootstrap=500, store="x", prefix="D", output_file="o"))


def test_the_primary_and_every_guard_are_read_at_their_declared_levels(monkeypatch):
    seen = []
    real, real_bleu = M.twoway, M.twoway_bleu
    monkeypatch.setattr(M, "twoway", lambda D, rs, *, level: (seen.append(level), real(D, rs, level=level))[1])
    monkeypatch.setattr(M, "twoway_bleu", lambda a, b, r, rs, *, level: (seen.append(("bleu", level)), real_bleu(a, b, r, rs, level=level))[1])
    o = decide(delta=.02, boot=40)
    assert seen[:4] == [.025, .025, .025, ("bleu", .025)]            # primary, specific, spotting, BLEU
    assert len(seen) > 30 and all(x in (.025, ("bleu", .025)) for x in seen)   # every bound, the changed-subset guard's included
    assert o["primary"]["changed_subset"]["likelihood_margin"]["lower_adjusted"] <= o["primary"]["changed_subset"]["likelihood_margin"]["ci95"][0] + 1e-12


def test_the_bootstrap_clusters_by_video():
    _, w = X.resamples_of(ALL, [0, 1, 2, 3, 30, 31], 300)
    assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 2] == w[:, 3]) and np.all(w[:, 4] == w[:, 5])
    assert not np.all(w[:, 0] == w[:, 2])


def test_the_verdict_is_written_once_and_only_on_the_plan_this_code_makes(tmp_path, monkeypatch):
    store = store_at(tmp_path)
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    monkeypatch.setattr(X, "make_plan", lambda st: {"x": 1})
    args = types.SimpleNamespace(declared_sha=DECLARED, bootstrap=X.BOOT, store="x", prefix=X.PREFIX, output_file=str(tmp_path / "v.json"))
    store.put(f"{X.PREFIX}/inputs/plan.json", b"{}")
    with pytest.raises(SystemExit, match="stored plan"):
        X.run_verdict(args)
    store.put(f"{X.PREFIX}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="write-once"):
        X.run_verdict(args)


def test_the_power_simulation_holds_its_level():
    out = X.simulate(sentences=200, reps=40, boot=100)
    assert set(out) >= {"level", "p1", "p2", "specific", "spotting", "bleu", "joint"} and out["level"] <= .15
    assert out["p1"] >= out["p2"] and out["joint"] <= min(out[c] for c in ("p1", "specific", "spotting", "bleu"))
    f = X.planning_figures(X.STACKED["margin"], sentences=359, draws=32)
    assert f["sentence_sd"] == pytest.approx(np.sqrt(359 * (.002434 ** 2 - .002224 ** 2 / 32))) and f["draw_sd"] == .002224
    c = X.simulate_changed(sentences=120, reps=30, boot=100)
    assert set(c) >= {"passes", "level", "se"} and 0 <= c["passes"] <= 1 and c["se"] > 0
    assert X.simulate_changed(sentences=120, truth=-.2, reps=20, boot=100)["passes"] == 0.


def test_the_motion_check_merges_draws():
    a = dict(draws=[201], base={"raw": {"pooled": 1.}}, differences={"B+F+Vt": {"raw": {"pooled": dict(mean=-.1, sd_over_draws=None, per_draw=[-.1])}}})
    b = dict(draws=[202], base={"raw": {"pooled": 2.}}, differences={"B+F+Vt": {"raw": {"pooled": dict(mean=-.3, sd_over_draws=None, per_draw=[-.3])}}})
    m = X.merge_motion(a, b)
    assert m["draws"] == [201, 202] and m["base"]["raw"]["pooled"] == 1.5
    assert m["differences"]["B+F+Vt"]["raw"]["pooled"]["mean"] == pytest.approx(-.2) and m["differences"]["B+F+Vt"]["raw"]["pooled"]["per_draw"] == [-.1, -.3]


# ---- first read stands, uploads ----------------------------------------------------------------------------------------------------

def store_at(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    return X.Store(DirectoryStore(tmp_path / "s"))


def rerun_without_cause_refuses(mod, tmp_path) -> bool:
    store = store_at(tmp_path)
    D, digest = mod.PREFIX, "d" * 64
    store.put(f"{D}/started/v1-{digest}-20261222T010000Zp0.json", b"{}")
    store.put(f"{D}/logs/20261222T010000Zp0.log", b"x")
    if not refuses(lambda: mod.check_rerun(store, D, 0, digest, PLACE, None, tmp_path / "o"), "rerun-cause"):
        return False
    return bool(mod.check_rerun(store, D, 0, digest, PLACE, "pod gone", tmp_path / "o2"))


def racing_start_refuses(mod, tmp_path, mp) -> bool:
    inner = store_at(tmp_path)
    D = mod.PREFIX

    class Racing(X.Store):
        def put(self, key, payload):
            out = inner.put(key, payload)
            if "/started/" in key and "Zp3" in key:
                inner.put(f"{D}/started/v1-{'e' * 64}-20261222T010001Zp3.json", b"{}")
            return out
    racing = Racing(inner._store)
    mp.setattr(mod, "open_store", lambda spec: racing)
    args = types.SimpleNamespace(store="x", prefix=D, run="20261222T010000Zp3", out_dir=str(tmp_path / "o"))
    return refuses(lambda: mod.run_start(args), "same time")


def test_preflight_keeps_first_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    digest = "d" * 64
    D = X.PREFIX
    store = store_at(tmp_path)
    store.put(f"{D}/caches/draw201/index.json", b"{}")
    store.put(f"{D}/draws/draw201/control.json", json.dumps(dict(code_digest=digest, environment=PLACE)).encode())
    assert X.check_rerun(store, D, 0, digest, PLACE, None, tmp_path / "o") == [k for k in X.PODS[0] if k != 201]
    store.put(f"{D}/partial/20261222T010000Zp0/draw206/run-draw206.json", b"{}")
    with pytest.raises(SystemExit, match="first read stands"):
        X.check_rerun(store, D, 0, digest, PLACE, "cause", tmp_path / "o")
    assert 206 not in X.check_rerun(store, D, 0, digest, PLACE, "cause", tmp_path / "o2", recover=("partial/20261222T010000Zp0/draw206",))
    with pytest.raises(SystemExit, match="other code"):
        X.check_rerun(store, D, 0, "e" * 64, PLACE, "cause", tmp_path / "o3", recover=("partial/20261222T010000Zp0/draw206",))
    store.put(f"{D}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="stands outside"):
        X.check_rerun(store, D, 0, digest, PLACE, "cause", tmp_path / "o4")


def test_a_void_stops_every_pod_and_any_rerun(tmp_path, monkeypatch):
    store = store_at(tmp_path)
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    D = X.PREFIX
    assert X.run_others(types.SimpleNamespace(store="x", prefix=D, run="20261222T010000Zp1")) == 0
    store.put(f"{D}/void/draw203-x.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        X.run_others(types.SimpleNamespace(store="x", prefix=D, run="20261222T010000Zp1"))
    with pytest.raises(SystemExit, match="voided"):
        X.check_rerun(store, D, 1, "d" * 64, PLACE, "c", tmp_path / "o")


def test_a_rerun_needs_a_cause_and_a_racing_start_marker_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    assert rerun_without_cause_refuses(X, tmp_path / "a") and racing_start_refuses(X, tmp_path / "b", monkeypatch)


def test_uploads_commit_each_draw_with_its_control_last_and_the_verdict_last():
    rels = ["draw201/control.json", "draw201/run-draw201.json", "draw201/recovered-from.json", "verdict.json", "plan.json"]
    assert sorted(rels, key=X.upload_rank) == ["draw201/recovered-from.json", "plan.json", "draw201/run-draw201.json", "draw201/control.json",
                                               "verdict.json"]
    assert X.pod_of_run("20261222T010000Zp4") == 4 and X.pod_of_run("20261222T010000Zp5") is None


def test_the_smoke_check_reproduces_a10_with_this_reads_engine(monkeypatch):
    seen = {}

    def fake_check(args):
        seen["compose"] = S.compose_one
        return 0
    monkeypatch.setattr(S, "run_smoke_check", fake_check)
    monkeypatch.setattr(X, "open_store", lambda spec: "store")
    real = S.compose_one
    assert X.run_smoke_check(types.SimpleNamespace(store="x", output_file="o", device="cpu")) == 0
    assert seen["compose"] is not real and S.compose_one is real
    with pytest.raises(SystemExit, match="official form only"):
        seen["compose"](BUNDLE, RES, {}, "t", ["go"], [None], [], margin=.1, cap=1.5, sample_id="x")


# ---- mutants ---------------------------------------------------------------------------------------------------------------------

def refuses(fn, match: str = "") -> bool:
    try:
        fn()
    except SystemExit as error:
        return match in str(error)
    except Exception:
        return False
    return False


MUTANTS = [
    ('non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN)', 'non_inferior=bool(lik["difference"] > -NI_MARGIN)'),
    ('non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN)', 'non_inferior=bool(lik["lower_adjusted"] > -2 * NI_MARGIN)'),
    ('bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN)', 'bleu_guard=True'),
    ('spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR)', 'spotting_guard=True'),
    ('sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN)', 'sentence_specific=True'),
    ('                  wrist_floor=wrist["passes"])', '                  wrist_floor=True)'),
    ('    wrist = S.wrist_floor(wrist_means(shards, base, idx), wrist_means(shards, arm, idx))', '    wrist = S.wrist_floor(wrist_means(shards, base, idx), wrist_means(shards, base, idx))'),
    ('    lik = diff("margin")', '    lik = diff("own")'),
    ('    lik = diff("margin")', '    lik = diff("margin", .05)'),
    ('DECISION = ("B+F+Vt", "B")', 'DECISION = ("B+F+V", "B")'),
    ('    adopted = primary["passes"]', '    adopted = primary["checks"]["non_inferior"]'),
    ('            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for x, y in zip(blank, first[1]) for a, b in zip(x, y)):', '            if False:'),
    ('            if frames != first[2]:', '            if False:'),
    ('        if c.get("reproduced") is not True:', '        if False:'),
    ('    if present and digests != {code_digest()}:', '    if False:'),
    ('    if "reserve" in key.lower():\n        return False\n', ''),
    ('        return int(m.group(1)) in DRAWS', '        return True'),
    ('    return key in exact or key.startswith(prefixes)', '    return True'),
    ('    m = STACKED_CACHE.match(key)\n    if m:\n        return int(m.group(1)) in DRAWS', '    m = re.match(r".*/caches/draw(\\d+)/", key)\n    if m:\n        return int(m.group(1)) in DRAWS'),
    ('    if len(rows) != STACKED_ENTRY_COUNT or any(str(CACHE_N) not in (r.get("chosen") or {}) for r in rows):', '    if False:'),
    ('        misses = stacked_complete(json.loads(raw), k)', '        misses = []'),
    ('            counts["excluded_text"] += 1', '            pass'),
    ('        if r["yid"] in videos:', '        if False:'),
    ('    texts["modality-set"] = {text_key(r["text"]) for r in modal["records"]} - {""}', '    texts["modality-set"] = {"-"}'),
    ('        if taken[r["yid"]] >= per_video:\n            continue', '        if False:\n            continue'),
    ('        if taken[r["yid"]] >= per_video:\n            counts["video_cap"] += 1', '        if False:\n            counts["video_cap"] += 1'),
    ('                misses.append(f"{sorted(held[p] & held[q])[0]}: in two cache parts")', '                pass'),
    ('    if any(s.get("draw") != draw for s in settings.values()):', '    if False:'),
    ('            if x.get("frames") != want["forms"][f]["frames"]:', '            if False:'),
    ('            if x.get("words") != want["forms"][f]["words"]:', '            if False:'),
    ('            if bool(x.get("copied_from")) != same:', '            if False:'),
    ('            elif same and any(x.get(k) != y.get(k) for k in READ_KEYS):', '            elif False:'),
    ('        for m in check_timing(want):', '        for m in []:'),
    ('        if x["frames"] != want or x["n"] != len(x["words"]):', '        if x["n"] != len(x["words"]):'),
    ('            if x["n"] * off["frames"] > off["n"] * x["frames"]:', '            if False:'),
    ('    if forms["B"]["frames"] != off["frames"] or forms["B+F+V"]["frames"] != off["frames"]:', '    if False:'),
    ('            if f in ("B", "B+F+Vt") or (x["words"], x["frames"]) != (t["words"], t["frames"]):', '            if f in ("B", "B+F+Vt") or x["words"] != t["words"]:'),
    ('        frames = TVL.timed_frames(f0, n0, w0, n, w, same=words == sel["O"]) if form in TIMED else f0',
     '        frames = f0'),
    ('    if plan_raw != json.dumps(make_plan(store), indent=1, sort_keys=True, default=float).encode():', '    if False:'),
    ('    if store.exists(f"{base}verdict.json"):\n        raise SystemExit("the verdict stands (write-once)")',
     '    if False:\n        raise SystemExit("the verdict stands (write-once)")'),
    ('    if earlier and not cause:', '    if False:'),
    ("    if others:\n        raise SystemExit(f\"{others[0]}: another start of pod {pod}'s read at the same time\")",
     "    if False:\n        raise SystemExit(f\"{others[0]}: another start of pod {pod}'s read at the same time\")"),
    ('        if not store.exists(key):\n            raise SystemExit(f"{key} is not stored: the plan waits',
     '        if False:\n            raise SystemExit(f"{key} is not stored: the plan waits'),
    ('    if entries.get("empty_density") != EMPTY_DENSITY:', '    if False:'),
    ('        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=ALPHA)',
     '        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=.05)'),
    ('               or (r["stratum"] == "natural" and r["forms"]["B+F+Vt"]["words"] != r["forms"]["B"]["words"])]',
     '               or (r["stratum"] == "natural" and r["forms"]["B+F+Vt"]["frames"] != r["forms"]["B"]["frames"])]'),
    ('        if [r["id"] for r in sh["rows"]] != signs or [r.get("stratum") for r in sh["rows"]] != kinds:',
     '        if [r["id"] for r in sh["rows"]] != signs:'),
    ('    return sorted(k for k in keys if k.startswith(f"{folder}/states/") and k not in named)', '    return []'),
    ('        if not store.list(folder + "/") or not orphans(store, folder):', '        if True:'),
    ('        if extra_keys is not None and (((sh.get("caches") or {}).get("extra") or {}).get("key") != extra_keys.get(k)',
     '        if extra_keys is not None and False and (((sh.get("caches") or {}).get("extra") or {}).get("key") != extra_keys.get(k)'),
    ('    perm, nxt = stratum_maps(list(kinds or ["natural"] * n))', '    perm, nxt = stratum_maps(["natural"] * n)'),
    ('    return M.resamples(len(DRAWS), [records[i]["video"] for i in idx], boot)', '    return M.resamples(len(DRAWS), [records[i]["id"] for i in idx], boot)'),
    ('else shards[k]["rows"][i]["forms"][form]["wrist"][rate][side] for i in idx] for k in DRAWS], float)',
     'else shards[k]["rows"][i]["forms"][form]["wrist"][rate][side] for i in idx[:5]] for k in DRAWS], float)'),
    ('    if len(natural) != SET_SENTENCES or n_changed_stratum != CHANGED_SENTENCES:', '    if False:'),
    ('        if [r["id"] for r in sh["rows"]] != signs or [r.get("stratum") for r in sh["rows"]] != kinds:', '        if False:'),
    ('    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)', '    sub["passes"] = True'),
    ('    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)',
     '    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -2 * CHANGED_MARGIN)'),
    ('    sub = margin_only(shards, records, *DECISION, changed, boot=boot)', '    sub = margin_only(shards, records, *DECISION, natural, boot=boot)'),
    ('               or (r["stratum"] == "natural" and r["forms"]["B+F+Vt"]["words"] != r["forms"]["B"]["words"])]', '               or False]'),
    ('    spot = diff("spotting")', '    spot = diff("recall")'),
    ('        if entries_sha256 is not None and sh.get("entries_sha256") != entries_sha256:', '        if False:'),
    ('        if extra_sha256 is not None and ((sh.get("caches") or {}).get("extra") or {}).get("entries_file") != extra_sha256:', '        if False:'),
    ('    return [f for f, sha in SAMPLING_SHA.items() if hashlib.sha256((root / f).read_bytes()).hexdigest() != sha]', '    return []'),
    ('    if changed:\n        raise SystemExit(f"{changed[0]} is not the sampling code', '    if False:\n        raise SystemExit(f"{changed[0]} is not the sampling code'),
    ('    if not smoke and extra.get("key") != (extra_key or f"{PREFIX}/caches/draw{draw}/index.json"):', '    if False:'),
    ('    if extra.get("entries_listed") != G.canonical_sha256(sorted(entries.get("extra") or [])):', '    if False:'),
    ('        for f in STRATUM_FORMS[s.get("stratum", "natural")]:\n            x = s["forms"][f]', '        for f in FORMS:\n            x = s["forms"][f]'),
    ('    if forms["B+F+t"]["words"] != forms["B"]["words"] or forms["B+F+t"]["frames"] != forms["B+F+Vt"]["frames"]:', '    if False:'),
    ('        if r["vid"] in clips:\n            counts["in_natural_set"] += 1', '        if False:\n            counts["in_natural_set"] += 1'),
    ('        if not changes(r["raw-text"]):\n            counts["unchanged"] += 1', '        if False:\n            counts["unchanged"] += 1'),
]

LIBRARY_MUTANTS = [
    ('    by_count = -(-frames0 * n // n0)', '    by_count = frames0 * n // n0'),
    ('    return max(frames0, by_count, by_weight)', '    return max(frames0, by_count)'),
    ('    return max(frames0, by_count, by_weight)', '    return max(by_count, by_weight)'),
    ('    if same or n == 0:\n        return frames0', '    if n == 0:\n        return frames0'),
    ('        return max(frames0, math.ceil(fps * n / float(empty_density) - 1e-9))', '        return frames0'),
    ('    return sum(w) + sum(gap_ratio * (a + b) / 2 for a, b in zip(w[:-1], w[1:]))', '    return sum(w)'),
]


def library_battery(lib) -> bool:
    try:
        rng = np.random.default_rng(1)
        for _ in range(500):
            f0, n0, n = int(rng.integers(12, 400)), int(rng.integers(1, 20)), int(rng.integers(1, 25))
            w0, w = float(rng.uniform(.2, 6.)), float(rng.uniform(.2, 7.))
            f = lib.timed_frames(f0, n0, w0, n, w)
            assert f >= f0 and n * f0 <= n0 * f and f * w0 >= f0 * w * (1 - 1e-12)
        assert lib.timed_frames(100, 5, 2., 7, 3., same=True) == 100
        assert lib.timed_frames(12, 0, 0., 1, .5) == 19
        assert lib.body_weight([.3, .5], .714) == pytest.approx(.8 + .714 * .4)
        assert lib.timed_frames(101, 3, 1., 4, 1.) == 135
        return True
    except (AssertionError, ValueError, ZeroDivisionError):
        return False


def battery(mod) -> bool:
    """The decision and hygiene expectations, on a module built from (possibly mutated) source; True when every one holds."""
    try:
        assert decide(mod, delta=-.005)["adopted"]
        assert not decide(mod, delta=-.05)["adopted"]
        assert not decide(mod, alternate=(.04, -.06), boot=400)["adopted"]
        for kw in (dict(spot=-.06), dict(spec=-.05), dict(bleu_bad=True), dict(wrist=.5), dict(blank_extra=.1)):
            assert not decide(mod, delta=.02, **kw)["adopted"], kw
        sh = draws()
        sh[207]["rows"][3]["forms"]["B+F+Vt"]["blank_own"] += .005
        assert decide(mod, shards=sh)["void"]
        assert decide(mod, shards=draws(frames_at=209))["void"]
        c = controls(draws())
        c[210]["reproduced"] = False
        assert decide(mod, shards=draws(), ctl=c)["void"]
        assert refuses(lambda: decide(mod, shards=draws(), ctl=controls(draws(), code_digest="c" * 64)))
        sh = draws(delta=.02)
        for k in sh:
            for r in sh[k]["rows"]:
                if "B+F+V" in r["forms"]:
                    r["forms"]["B+F+V"]["own"] -= .2
        assert decide(mod, shards=sh)["adopted"]                          # the untimed form is report only
        assert not decide(mod, delta=.02, changed_delta=-.1)["adopted"]   # the changed-subset guard
        o = decide(mod, delta=0., changed_delta=-.065)
        assert not o["adopted"] and o["primary"]["changed_subset"]["likelihood_margin"]["lower_adjusted"] > -.06
        assert decide(mod, delta=0., changed_delta=-.1)["primary"]["changed_subset"]["sentences"] == C_N + S_N // 5
        assert decide(mod, delta=.02, spot_both=-.1)["primary"]["checks"]["spotting_guard"]
        _, w = mod.resamples_of(ALL, [0, 1, 30, 31], 200)
        assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 2] == w[:, 3])
        sh = draws()
        for k in sh:
            sh[k]["rows"][S_N - 1]["forms"]["B+F+Vt"]["wrist"]["raw"]["pooled"] += 3.
        assert mod.wrist_means(sh, "B+F+Vt", list(range(S_N)))["raw"]["pooled"] == pytest.approx(1.2 + 3. / S_N)
        assert refuses(lambda: decide(mod, n_natural=S_N + 1), "natural")
        sh = draws()
        sh[211]["rows"] = sh[211]["rows"][1:] + sh[211]["rows"][:1]
        assert decide(mod, shards=sh)["void"]
        sh = draws()                                                      # ids swapped, frames and blanks in place: only the order check sees it
        sh[211]["rows"][0]["id"], sh[211]["rows"][5]["id"] = sh[211]["rows"][5]["id"], sh[211]["rows"][0]["id"]
        assert decide(mod, shards=sh)["void"]
        assert decide(mod, delta=0., blank_extra=.1)["primary"]["checks"]["non_inferior"] is False
        sh = draws()                                                      # stratum labels swapped, everything else in place
        sh[214]["rows"][1]["stratum"], sh[214]["rows"][S_N]["stratum"] = "changed", "natural"
        sh[214]["rows"][1]["forms"], sh[214]["rows"][S_N]["forms"] = sh[214]["rows"][1]["forms"], sh[214]["rows"][S_N]["forms"]
        assert any("in their order" in r for r in decide(mod, shards=sh)["void_reasons"])
        sh = draws()
        assert decide(mod, shards=sh, extra_keys={k: "X" for k in sh})["void"] is False
        c = controls(sh, extra_cache="X")
        c[215]["extra_cache"] = "Y"
        assert decide(mod, shards=sh, ctl=c, extra_keys={k: "X" for k in sh})["void"]
        assert extra_folder_battery(mod)
        assert read_strata_battery(mod)
        crowd = [oasl(f"w{i}", "Y9", f"t{i}") for i in range(5)]
        assert refuses(lambda: mod.draw_changed(crowd, [], lambda t: True, n=3, per_video=2), "changed sentences")
        sh = draws()
        sh[212]["entries_sha256"] = "F"
        assert decide(mod, shards=sh)["void"]
        sh = draws()
        sh[213]["caches"]["extra"]["entries_file"] = "Y"
        assert decide(mod, shards=sh)["void"]
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            assert mod.sampling_path_misses(pinned_tree(Path(t))) == []
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "scripts").mkdir()
            (Path(t) / "signtranslator/generation").mkdir(parents=True)
            for f in mod.SAMPLING_SHA:
                (Path(t) / f).write_bytes(b"x")
            assert len(mod.sampling_path_misses(Path(t))) == 7
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "sampling_path_misses", lambda root=None: ["x"])
            assert refuses(lambda: mod.make_plan(None), "reuse does not hold")
        natural = [oasl("n1", "Y1", "a")]
        rows = natural + [oasl(f"v{i}", f"Y{i}", f"t{i}") for i in range(2, 12)]
        got, _ = mod.draw_changed(rows, natural, lambda t: t != "t3", n=5, per_video=2)
        assert "n1" not in {r["vid"] for r in got} and "v3" not in {r["vid"] for r in got}
        few = [oasl("n1", "Y1", "a"), oasl("v2", "Y2", "t2"), oasl("v3", "Y3", "t3"), oasl("v4", "Y1", "t4")]
        assert len(mod.draw_changed(few, few[:1], lambda t: t != "t3", n=2, per_video=2)[0]) == 2
        assert refuses(lambda: mod.draw_changed(few, few[:1], lambda t: t != "t3", n=3, per_video=2), "changed sentences")
        for key in ("acquisition/x/reserve/y.json", f"{mod.PREFIX}/inputs/reserve.json", f"{R20}/stacked-read/caches/draw233/index.json",
                    f"{R20}/stacked-read/verdict.json", f"{R20}/modality-read/draws/draw201/run-draw201.json", f"{R20}/modality-read/inputs/plan.json",
                    f"{R20}/modality-read/caches/draw201/index.json", f"{R20}/stacked-read/caches/draw201/shard-0-of-4.json"):
            assert not mod.allowed(key), key
        seen, real = [], M.twoway
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "twoway", lambda D, rs, *, level: (seen.append(level), real(D, rs, level=level))[1])
            decide(mod, delta=.02, boot=40)
        assert seen[:3] == [.025, .025, .025] and all(x == .025 for x in seen)
        from round20_lib import text_key
        rows = [oasl("va", "ya", "I will go home."), oasl("vb", "yb", "Will the d20 go home?"), oasl("vc", "YT", "We will go home."),
                oasl("vd", "yd", "I will eat rice.")]
        out, counts = mod.eligible(rows, {"d20": {text_key("Will the d20 go home?")}}, {"YT"})
        assert [r["vid"] for r in out] == ["va", "vd"] and counts["excluded_text"] == 1
        rows = [oasl(f"v{i}", "y0", "t") for i in range(5)] + [oasl("w", "y1", "t")]
        assert refuses(lambda: mod.draw_set(rows, n=4, per_video=2))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "exclusions", lambda store: ({}, set()))
            body = dict(records=[dict(text=f"sentence number {i}") for i in range(600)])
            mp.setattr(G, "pinned", lambda store, pin: json.dumps(body).encode())
            assert len(mod.exclusions(None)[0]["modality-set"]) == 600
        parts = dict(stacked=cache(["go"]), extra=cache(["go"]))
        assert mod.cache_misses(parts, 201, ["go"])
        assert mod.cache_misses(dict(parts, extra=cache(["rice"], draw=202)), 201, ["rice"])
        assert any("another draw" in m for m in mod.cache_misses({p: cache([p], draw=202) for p in X.CACHE_PARTS}, 201, ["stacked"]))
        rec = mod.timing_record("I don't eat rice.", RES, BUNDLE)
        assert rec["forms"]["B+F+Vt"]["frames"] > rec["official"]["frames"] and mod.check_timing(rec) == []
        bad = json.loads(json.dumps(rec))
        bad["forms"]["B+F+Vt"]["frames"] = bad["official"]["frames"]
        assert mod.check_timing(bad)
        bad = json.loads(json.dumps(rec))
        bad["forms"]["B+F+Vt"]["frames"] = bad["official"]["frames"] + 1
        bad["forms"]["B+F+Vt"]["n"] = 3
        assert any("rule's frames" in m or "denser" in m for m in mod.check_timing(bad))
        bad = json.loads(json.dumps(rec))
        bad["forms"]["B+F+V"]["frames"] += 1
        assert mod.check_timing(bad)
        bad = json.loads(json.dumps(rec))
        bad["forms"]["B+F+Vt"]["frames"] += 1                            # longer than the rule: only the rule's own check sees it
        assert [m for m in mod.check_timing(bad) if "rule's frames" in m]
        bad = json.loads(json.dumps(rec))
        bad["forms"]["B+F+Vt"]["frames"] = bad["official"]["frames"]
        with pytest.MonkeyPatch.context() as mp:                         # a wrong rule in the library: the invariants still see it
            mp.setattr(mod.TVL, "timed_frames", lambda f0, *a, **k: f0)
            assert [m for m in mod.check_timing(bad) if "denser" in m] and [m for m in mod.check_timing(bad) if "plan weight" in m]
        bad = json.loads(json.dumps(rec))
        bad["forms"]["B+F+t"]["frames"] = bad["official"]["frames"]
        assert [m for m in mod.check_timing(bad) if "B+F+t" in m]
        entries, _ = mod.entries_payload(RECORDS[:6] + CHANGED[:2], RES, BUNDLE, {"stacked": {"go": 1., "home": 1.}}, smoke=False)
        entries = dict(entries, _sha256="E")
        assert mod.read_plan(entries["sentences"])["B+F+V"] == [0, 3, 4]
        plan = plan_for()
        good = shard_for(201, entries, plan)
        assert mod.control_rows(good, plan, entries, draw=201) == []
        for change in (lambda b: b["rows"][0]["forms"]["B+F+Vt"].__setitem__("frames", 33),
                       lambda b: b["rows"][0]["forms"]["B+F+Vt"].__setitem__("words", ["eat", "rice"]),
                       lambda b: b["rows"][1]["forms"]["B+F+V"].pop("copied_from"),
                       lambda b: b["rows"][1]["forms"]["B+F+V"].__setitem__("own", .9),
                       lambda b: b["caches"]["extra"].__setitem__("draw", 202),
                       lambda b: b["caches"]["extra"].__setitem__("key", f"{X.PREFIX}/caches/draw202/index.json"),
                       lambda b: b["caches"]["extra"].__setitem__("entries_listed", "0" * 64)):
            bad = json.loads(json.dumps(good))
            change(bad)
            assert mod.control_rows(bad, plan, entries, draw=201)
        e2 = json.loads(json.dumps(entries))
        e2["sentences"][0]["forms"]["B+F+Vt"]["frames"] += 1             # an entries list off the rule, the shard matching it
        e2["sentences"][0]["forms"]["B+F+Vt+M"]["frames"] += 1
        sh = json.loads(json.dumps(good))
        for f in ("B+F+Vt", "B+F+Vt+M"):
            sh["rows"][0]["forms"][f]["frames"] += 1
        assert [m for m in mod.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201) if "rule's frames" in m]
        assert mod.control_rows(good, plan, dict(entries, empty_density=1.3), draw=201)
        with tempfile.TemporaryDirectory() as t, pytest.MonkeyPatch.context() as mp:
            t = Path(t)
            st = store_at(t / "s")
            st._store.put(f"{S.PREFIX}/caches/draw201/index.json", json.dumps(stacked_index()).encode())
            assert refuses(lambda: mod.stored_caches(st, [201, 202]), "plan waits")
            st._store.put(f"{S.PREFIX}/caches/draw202/index.json", json.dumps(stacked_index(draw=202, n=5)).encode())
            assert refuses(lambda: mod.stored_caches(st, [201, 202]), "incomplete")
            assert mod.stored_caches(st, [201])["201"]["stacked"]
            mp.setattr(mod, "rule_sha256", lambda: "r" * 64)
            assert rerun_without_cause_refuses(mod, t / "a")
            assert racing_start_refuses(mod, t / "b", mp)
            st = store_at(t / "v")
            mp.setattr(mod, "check_declared", lambda sha: DECLARED)
            mp.setattr(mod, "open_store", lambda spec: st)
            mp.setattr(mod, "make_plan", lambda s_: {"x": 1})
            args = types.SimpleNamespace(declared_sha=DECLARED, bootstrap=mod.BOOT, store="x", prefix=mod.PREFIX, output_file=str(t / "v.json"))
            st.put(f"{mod.PREFIX}/inputs/plan.json", b"{}")
            assert refuses(lambda: mod.run_verdict(args), "stored plan")
            st.put(f"{mod.PREFIX}/verdict.json", b"{}")
            assert refuses(lambda: mod.run_verdict(args), "write-once")
        return True
    except (AssertionError, SystemExit, KeyError, IndexError, TypeError, ValueError) as error:
        if DEBUG:
            raise
        return False


DEBUG = False


def module_from(source: str):
    mod = types.ModuleType("timed_vocab_read_mutant")
    mod.__file__ = str(ROOT / "scripts/timed_vocab_read.py")
    exec(compile(source, "timed_vocab_read_mutant", "exec"), mod.__dict__)
    return mod


def library_from(source: str):
    mod = types.ModuleType("timed_vocabulary_mutant")
    exec(compile(source, "timed_vocabulary_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE)) and library_battery(library_from(LIBRARY))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))


@pytest.mark.parametrize("old,new", LIBRARY_MUTANTS)
def test_every_library_mutant_is_killed(old, new):
    assert LIBRARY.count(old) == 1, old
    assert not library_battery(library_from(LIBRARY.replace(old, new)))


# ---- the job -----------------------------------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_order():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ('EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}', "smoke-check --output-file", 'cache 201 "$D/smoke/cache-$RUN"', '--void-prefix "$D/void"',
                   'TV_CACHE_ONLY', '--store-key "$D/inputs/plan.json"', 'run start --prefix "$D" --run "$RUN"', 'run others --prefix "$D"',
                   '"$D/partial/$RUN"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-14400}', '--store-key "$D/inputs/entries.json"', 'TIMED-VOCAB-READ-DONE',
                   '> "$W/quiet/$name.log" 2>&1', 'BUDGET_SECONDS=${BUDGET_SECONDS:-158400}', 'case "$POD" in 0|1|2|3|4)', '--extra-cache-key',
                   'D=$O/round20/timed-vocab-read', 'T=scripts/timed_vocab_read.py'):
        assert needle in job, needle
    assert "MR_" not in job and "modality_read.py" not in job and "round20/modality-read" not in job
    smoke = job.index("smoke-check --output-file")
    declared = job.index('[ -n "${TV_DECLARED:-}" ] || { alert "TV_DECLARED is not set: no declared read')
    assert smoke < declared < job.index("run preflight") < job.index('--store-key "$D/inputs/plan.json"') < job.index("run start")
    assert job.index("TV_CACHE_ONLY:-0") < job.index('--store-key "$D/inputs/plan.json"')
    assert job.index('upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k"') > job.index('read_draw "$k"')
    assert job.count('python $T extra-prefix --draw "$k"') == 2 and 'read_draw "$k" "$OUT/draw$k" "$OUT/plan.json" "$E/entries.json" "$XP"' in job
    assert "make_store" not in job


def test_a_rerun_of_the_cache_builds_only_the_shards_not_stored(tmp_path):
    """C1: the job's ``cache`` function skips a stored shard (round20_word_cache.py refuses to write one again) and a stored index; the
    missing shards run and the merge follows."""
    job = JOB.read_text()
    body = job[job.index("cache() {"):job.index("\n}\n", job.index("cache() {")) + 3]
    log = tmp_path / "calls.log"
    harness = tmp_path / "h.sh"
    harness.write_text(f"""#!/bin/bash
W={tmp_path}; THREADS=4; CACHE_TIMEOUT=60; STEP_TIMEOUT=60; WC=wc.py; RECIPE=""
mkdir -p "$W/quiet"
step() {{ "$@"; }}
alert() {{ echo "ALERT $*"; }}
quiet() {{ shift 2; "$@"; }}
sha_of() {{ echo s; }}
stored() {{ case "$1" in *shard-0-of-4.json|*shard-2-of-4.json) return 0 ;; *index.json) [ -n "${{INDEX:-}}" ] ;; *) return 1 ;; esac; }}
python() {{ echo "$*" >> {log}; }}
timeout() {{ shift 3; "$@"; }}
{body}
cache 201 P/caches/draw201 e.json 16 4,8,16
""")
    r = subprocess.run(["bash", str(harness)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text().splitlines()
    shards = sorted(c.split("--shard ")[1].split()[0] for c in calls if " run " in f" {c} ")
    assert shards == ["1", "3"] and any(c.startswith("wc.py merge") for c in calls)
    assert "cache shard 0 stored" in r.stdout and "cache shard 2 stored" in r.stdout
    log.unlink()
    r = subprocess.run(["bash", str(harness)], capture_output=True, text=True, env=dict(PATH="/usr/bin:/bin", INDEX="1"))
    assert r.returncode == 0 and "extra cache stored" in r.stdout and not log.exists()


def test_a_failed_shard_does_not_stop_its_siblings(tmp_path):
    """C2(a): a shard that fails leaves its siblings running to their end (each stores its shard file); the draw's cache then fails, without
    a merge."""
    job = JOB.read_text()
    body = job[job.index("cache() {"):job.index("\n}\n", job.index("cache() {")) + 3]
    assert 'kill "$q"' not in body
    log = tmp_path / "calls.log"
    harness = tmp_path / "h.sh"
    harness.write_text(f"""#!/bin/bash
W={tmp_path}; THREADS=4; CACHE_TIMEOUT=60; STEP_TIMEOUT=60; WC=wc.py; RECIPE=""
mkdir -p "$W/quiet"
step() {{ "$@"; }}
alert() {{ echo "ALERT $*"; }}
quiet() {{ shift 2; "$@"; }}
sha_of() {{ echo s; }}
stored() {{ return 1; }}
python() {{ case "$*" in *"--shard 0 "*) return 1 ;; *"--shard 3 "*) sleep 2; echo "done 3" >> {log} ;; *) echo "$*" >> {log} ;; esac; }}
timeout() {{ shift 3; "$@"; }}
{body}
cache 201 P/caches/draw201 e.json 16 4,8,16
echo "status $?"
""")
    r = subprocess.run(["bash", str(harness)], capture_output=True, text=True)
    calls = log.read_text().splitlines()
    assert "done 3" in calls and "status 1" in r.stdout and "a cache shard failed" in r.stdout
    assert not any(c.startswith("wc.py merge") for c in calls)


def test_the_word_cache_accepts_the_extra_entries_at_the_stacked_draws(tmp_path):
    import round20_word_cache as WC
    entries = tmp_path / "e.json"
    entries.write_text(json.dumps(dict(entries={"three": 1.2})))
    sha = hashlib.sha256(entries.read_bytes()).hexdigest()
    got = WC.select_entries(types.SimpleNamespace(entries_file=str(entries), entries_sha256=sha, mix_key="M", mix_sha256="S"), None)
    assert got[0] == ["three"]
