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
                   "cbbde609", "d607ff8d", "1ddc043a", "301 entries", "2c7471d", "$1.09", "19:48 UTC", "independent review", "522 videos", "B+F+Vt", "B+F+V",
                   "B+F+Vt+M", "1.236", "0.848", "18,289", "2,839", "1.533", "1.546", "1.621", "1.637", "max(", "duration-matched"):
        assert figure in text, figure
    assert (X.NI_MARGIN, X.SPECIFIC_MARGIN, X.BLEU_MARGIN, X.SPOT_FLOOR, X.ALPHA, X.BOOT) == (.015, .015, .5, -.02, .025, 10000)
    assert X.FORMS == ("B", "B+F+V", "B+F+Vt", "B+F+Vt+M") and X.DECISION == ("B+F+Vt", "B") and X.TIMED == ("B+F+Vt", "B+F+Vt+M")
    assert (X.SET_SENTENCES, X.PER_VIDEO, X.MIN_TOKENS, X.MAX_TOKENS) == (800, 2, 3, 40)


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

RECORDS = [dict(id=f"s{i}", text=t, video=f"y{i // 2}") for i, t in enumerate(["I don't eat rice.", "The big dog.", "I will go home.",
                                                              "I have 3 dogs at home.", "We don't cook.", "We eat rice at home."] * 5)]
S_N = len(RECORDS)


def entries_for(records, cached=None):
    payload, extra = X.entries_payload(records, RES, BUNDLE, cached if cached is not None else {"stacked": {"go": 1., "home": 1.}}, smoke=False)
    return dict(payload, _sha256="E"), extra


def test_entries_list_every_form_and_the_extra_only_what_the_stored_caches_lack():
    payload, extra = entries_for(RECORDS[:6])
    assert set(payload["entries"]) == {"not", "eat", "rice", "big", "dog", "go", "home", "future", "three", "cook"}
    assert set(extra["entries"]) == set(payload["entries"]) - {"go", "home"} and payload["empty_density"] == TV.EMPTY_DENSITY
    assert [s["id"] for s in payload["sentences"]] == [r["id"] for r in RECORDS[:6]] and all(X.check_timing(s) == [] for s in payload["sentences"])
    with pytest.raises(SystemExit, match="other seconds"):
        entries_for(RECORDS[:6], {"stacked": {"go": 2.}})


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


# ---- reads: copied only where the state is B+F+Vt's ------------------------------------------------------------------------------

def test_reads_are_planned_only_where_a_form_differs_from_the_timed_form():
    entries, _ = entries_for(RECORDS[:6])
    todo = X.read_plan(entries["sentences"])
    assert todo["B"] == todo["B+F+Vt"] == list(range(6))
    assert todo["B+F+V"] == [0, 3, 4]                                  # V lengthened: don't, 3, don't
    assert todo["B+F+Vt+M"] == [2]                                     # will go home: modality adds FUTURE
    reads = {f: [dict(own=float(i), f=f) if i in todo[f] else None for i in range(6)] for f in X.FORMS}
    full = X.fill_copies(reads, todo)
    assert full["B+F+V"][1] == dict(own=1., f="B+F+Vt", copied_from="B+F+Vt") and full["B+F+V"][0] == dict(own=0., f="B+F+V")
    assert all("copied_from" not in x for f in ("B", "B+F+Vt") for x in full[f])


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
        for f in X.FORMS:
            x = dict(t, frames=s["forms"][f]["frames"], words=s["forms"][f]["words"], fit="fitted")
            if i not in todo[f]:
                x["copied_from"] = "B+F+Vt"
            forms[f] = x
        rows.append(dict(id=s["id"], forms=forms))
    c = cache([], draw=k)["settings"]
    caches = dict(stacked=dict(draw=k, samples=16, recipe=c, sha256=plan["caches"][str(k)]["stacked"]),
                  extra=dict(draw=k, samples=16, recipe=c, sha256="x"))
    out = dict(plan_sha256="P", entries_sha256="E", forms=list(X.FORMS), draw=k, set_sha256=X.SET_SHA, rows=rows, caches=caches)
    out.update(kw)
    return out


def control_entries():
    entries, _ = entries_for(RECORDS[:6])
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
            (lambda b: b["caches"]["stacked"].__setitem__("sha256", "0" * 64), "stacked cache is not the plan's"),
            (lambda b: b["caches"]["stacked"].__setitem__("samples", 4), "stacked cache"),
            (lambda b: b.__setitem__("rows", b["rows"][::-1]), "in order"),
            (lambda b: b["rows"][1]["forms"]["B+F+V"].pop("copied_from"), "copied where"),
            (lambda b: b["rows"][0]["forms"]["B+F+V"].__setitem__("copied_from", "B+F+Vt"), "copied where"),
            (lambda b: b["rows"][1]["forms"]["B+F+V"].__setitem__("own", .9), "copied reads"),
            (lambda b: b["rows"][1]["forms"]["B"].__setitem__("copied_from", "B+F+Vt"), "copied where")):
        bad = json.loads(json.dumps(good))
        change(bad)
        assert any(needle in m for m in X.control_rows(bad, plan, entries, draw=201)), needle
    assert X.control_rows(dict(good, set_sha256="other"), plan, entries, draw=201)
    assert X.control_rows(good, plan, entries, draw=233)
    assert X.control_rows(good, plan, dict(entries, empty_density=1.3), draw=201)
    e2 = json.loads(json.dumps(entries))
    e2["sentences"][0]["forms"]["B+F+Vt"]["frames"] = e2["sentences"][0]["official"]["frames"]
    sh = json.loads(json.dumps(good))
    sh["rows"][0]["forms"]["B+F+Vt"]["frames"] = e2["sentences"][0]["official"]["frames"]
    assert any("rule's frames" in m for m in X.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201))


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

WRIST_SPAN = {"raw": {"pooled": 1.2, "left": 1.2, "right": 1.2}, "3hz": {"pooled": 1., "left": 1., "right": 1.}}


def draws(delta=0., spot=0., spec=0., bleu_bad=False, wrist=0., blank_extra=0., seed=0, alternate=None, frames_at=None):
    """{draw: shard}: B+F+Vt shifted by ``delta`` over B, its wrist readings by ``wrist`` (shoulder widths per second)."""
    rng = np.random.default_rng(seed)
    out = {}
    for j, k in enumerate(X.DRAWS):
        rows = []
        dk = rng.normal() * .004
        shift = delta if alternate is None else alternate[j % 2]
        for i, r in enumerate(RECORDS):
            base_own = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            fr = {}
            for f in X.FORMS:
                t = f != "B"
                own = base_own + (shift + rng.normal() * .002 if t else 0.)
                fr[f] = dict(own=own, deranged=own - .1 - (spec if t else 0.), blank_own=.2 + (blank_extra if t else 0.), tokens=10,
                             frames=100 + i + (10 if f in X.TIMED else 0), recall=.5 + (spot if t else 0.) + rng.normal() * .01,
                             recall_mismatched=.1,
                             wrist={rate: {side: v + (wrist if t else 0.) for side, v in sides.items()} for rate, sides in WRIST_SPAN.items()},
                             hypothesis="zzz qqq" if (t and bleu_bad) else " ".join(r["text"].split()[:4]), words=["go"] * (2 if t else 1))
            rows.append(dict(id=r["id"], forms=fr))
        if frames_at == k:
            rows[2]["forms"]["B+F+Vt"]["frames"] = 999
        out[k] = dict(kind="timed-vocab-read-draw", draw=k, smoke=False, rows=rows, plan_sha256="P")
    return out


def controls(shards, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, plan_sha256="P"), **kw) for k in shards}


def decide(mod=None, boot=200, shards=None, ctl=None, **kw):
    mod = mod or X
    shards = shards or draws(**kw)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", S_N)
        return mod.verdict(plan_for(), shards, ctl or controls(shards), RECORDS, {}, declared=DECLARED, boot=boot)


def test_non_inferiority_adopts_and_superiority_is_reported():
    o = decide(delta=-.005)
    assert not o["void"] and o["adopted"] and not o["primary"]["superior"] and o["primary"]["likelihood_margin"]["draws"] == 32
    assert o["primary"]["arm"] == "B+F+Vt" and o["primary"]["base"] == "B"
    o = decide(delta=.05)
    assert o["adopted"] and o["primary"]["superior"] and o["headline"]["superiority_claimed"] and "superior" in o["outcome"]
    o = decide(delta=-.05)
    assert not o["adopted"] and not o["primary"]["checks"]["non_inferior"] and "fails" in o["outcome"]


@pytest.mark.parametrize("kw,check", [
    (dict(spot=-.06), "spotting_guard"), (dict(spec=-.05), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"), (dict(wrist=.5), "wrist_floor"),
])
def test_each_guard_alone_blocks_adoption(kw, check):
    o = decide(delta=.02, **kw)
    assert o["primary"]["checks"][check] is False and not o["adopted"]
    assert all(v for c, v in o["primary"]["checks"].items() if c != check)


def test_the_wrist_floor_reads_the_timed_form_against_the_official_one():
    import w5_variant_verdict as V
    assert X.wrist_means(draws(wrist=.01), "B+F+Vt")["raw"]["pooled"] == pytest.approx(1.21)
    o = decide(delta=.02, wrist=-.01)
    assert o["primary"]["checks"]["wrist_floor"] and o["primary"]["wrist"]["base"]["raw"]["pooled"] == pytest.approx(1.2)
    assert all(V.SPAN[r][s][0] <= WRIST_SPAN[r][s] <= V.SPAN[r][s][1] for r in V.SPAN for s in V.SPAN[r])


def test_the_margin_is_over_each_forms_own_blank():
    o = decide(delta=0., blank_extra=.1)
    assert o["primary"]["likelihood_margin"]["difference"] == pytest.approx(-.1, abs=.01) and not o["adopted"]


def test_the_bound_not_the_point_decides():
    o = decide(alternate=(.04, -.06), boot=400)
    lm = o["primary"]["likelihood_margin"]
    assert lm["difference"] > -.015 and not o["primary"]["checks"]["non_inferior"] and not o["adopted"]


def test_report_only_rows_and_the_density_read():
    o = decide(delta=.01)
    assert set(o["report_only"]) == {"B+F+V against B", "B+F+Vt against B+F+V", "B+F+Vt+M against B", "B+F+Vt+M against B+F+Vt"}
    assert all(r["report_only"] for r in o["report_only"].values()) and not o["primary"]["report_only"]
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
    for kw in (dict(rule_sha256="b" * 64), dict(code_digest="c" * 64)):
        with pytest.raises(SystemExit):
            decide(shards=draws(), ctl=controls(draws(), **kw))
    sh4 = draws()
    del sh4[232]
    with pytest.raises(SystemExit, match="not final"):
        decide(shards=sh4)


def test_the_verdict_refuses_another_bootstrap(monkeypatch):
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    with pytest.raises(SystemExit, match="10000"):
        X.run_verdict(types.SimpleNamespace(declared_sha=DECLARED, bootstrap=500, store="x", prefix="D", output_file="o"))


def test_the_primary_and_every_guard_are_read_at_their_declared_levels(monkeypatch):
    seen = []
    real, real_bleu = M.twoway, M.twoway_bleu
    monkeypatch.setattr(M, "twoway", lambda D, rs, *, level: (seen.append(level), real(D, rs, level=level))[1])
    monkeypatch.setattr(M, "twoway_bleu", lambda a, b, r, rs, *, level: (seen.append(("bleu", level)), real_bleu(a, b, r, rs, level=level))[1])
    decide(delta=.02, boot=40)
    assert seen[:4] == [.025, .025, .025, ("bleu", .025)]            # primary, specific, spotting, BLEU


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
    ('    wrist = S.wrist_floor(wrist_means(shards, base), wrist_means(shards, arm))', '    wrist = S.wrist_floor(wrist_means(shards, base), wrist_means(shards, base))'),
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
    ('        if taken[r["yid"]] >= per_video:', '        if False:'),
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
                r["forms"]["B+F+V"]["own"] -= .2
        assert decide(mod, shards=sh)["adopted"]                          # the untimed form is report only
        for key in ("acquisition/x/reserve/y.json", f"{mod.PREFIX}/inputs/reserve.json", f"{R20}/stacked-read/caches/draw233/index.json",
                    f"{R20}/stacked-read/verdict.json", f"{R20}/modality-read/draws/draw201/run-draw201.json", f"{R20}/modality-read/inputs/plan.json",
                    f"{R20}/modality-read/caches/draw201/index.json", f"{R20}/stacked-read/caches/draw201/shard-0-of-4.json"):
            assert not mod.allowed(key), key
        seen, real = [], M.twoway
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(M, "twoway", lambda D, rs, *, level: (seen.append(level), real(D, rs, level=level))[1])
            decide(mod, delta=.02, boot=40)
        assert seen[:3] == [.025, .025, .025]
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
        entries, _ = mod.entries_payload(RECORDS[:6], RES, BUNDLE, {"stacked": {"go": 1., "home": 1.}}, smoke=False)
        entries = dict(entries, _sha256="E")
        assert mod.read_plan(entries["sentences"])["B+F+V"] == [0, 3, 4]
        plan = plan_for()
        good = shard_for(201, entries, plan)
        assert mod.control_rows(good, plan, entries, draw=201) == []
        for change in (lambda b: b["rows"][0]["forms"]["B+F+Vt"].__setitem__("frames", 33),
                       lambda b: b["rows"][0]["forms"]["B+F+Vt"].__setitem__("words", ["eat", "rice"]),
                       lambda b: b["rows"][1]["forms"]["B+F+V"].pop("copied_from"),
                       lambda b: b["rows"][1]["forms"]["B+F+V"].__setitem__("own", .9),
                       lambda b: b["caches"]["extra"].__setitem__("draw", 202)):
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
        import tempfile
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
    except (AssertionError, SystemExit, KeyError, IndexError, TypeError, ValueError):
        return False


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
                   '"$D/partial/$RUN"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-10800}', '--store-key "$D/inputs/entries.json"', 'TIMED-VOCAB-READ-DONE',
                   '> "$W/quiet/$name.log" 2>&1', 'BUDGET_SECONDS=${BUDGET_SECONDS:-122400}', 'case "$POD" in 0|1|2|3|4)', '--extra-cache-key',
                   'D=$O/round20/timed-vocab-read', 'T=scripts/timed_vocab_read.py'):
        assert needle in job, needle
    assert "MR_" not in job and "modality_read.py" not in job and "round20/modality-read" not in job
    smoke = job.index("smoke-check --output-file")
    declared = job.index('[ -n "${TV_DECLARED:-}" ] || { alert "TV_DECLARED is not set: no declared read')
    assert smoke < declared < job.index("run preflight") < job.index('--store-key "$D/inputs/plan.json"') < job.index("run start")
    assert job.index("TV_CACHE_ONLY:-0") < job.index('--store-key "$D/inputs/plan.json"')
    assert job.index('upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k"') > job.index('read_draw "$k"')
    assert "make_store" not in job


def test_the_word_cache_accepts_the_extra_entries_at_the_stacked_draws(tmp_path):
    import round20_word_cache as WC
    entries = tmp_path / "e.json"
    entries.write_text(json.dumps(dict(entries={"three": 1.2})))
    sha = hashlib.sha256(entries.read_bytes()).hexdigest()
    got = WC.select_entries(types.SimpleNamespace(entries_file=str(entries), entries_sha256=sha, mix_key="M", mix_sha256="S"), None)
    assert got[0] == ["three"]
