"""The timing floor and cap read (signtranslator/generation/timing_floor_cap.py, scripts/timing_floor_cap_read.py,
runpod/fleet/timing_floor_cap_read.sh, reports/timing_floor_cap_rule.md, unfinished until declared): T* (the cap, then the floor; the
core arithmetic is the composition's), each sentence's frames, the store's hygiene, the three cache parts, reads copied only where a form's
frames are its source's, the per-draw control, the primary and every guard (the length guard included), void and refusals, the rule file's
declarability, mutants of the decision and hygiene code, and the job. No R2, no GPU, no instrument."""
import hashlib
import json
import math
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
import timed_vocab_read as TVR  # noqa: E402
import timing_floor_cap_read as X  # noqa: E402
import vocab_gate as G  # noqa: E402
from signtranslator.generation import compositional_grammar as cg  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402
from signtranslator.generation import timing_floor_cap as TFL  # noqa: E402

JOB = ROOT / "runpod/fleet/timing_floor_cap_read.sh"
SOURCE = (ROOT / "scripts/timing_floor_cap_read.py").read_text()
LIBRARY = (ROOT / "signtranslator/generation/timing_floor_cap.py").read_text()
DECLARED = "a" * 64
R20 = X.R20
VOCAB = {w: s for w, s in (("future", 1.), ("must", 1.), ("maybe", 1.), ("go", 1.2), ("home", 1.5), ("house", 1.), ("not", 1.1), ("should", 1.),
                           ("cook", 1.3), ("rice", 1.), ("store", 1.), ("eat", 1.4), ("big", 1.), ("dog", 1.6), ("three", 2.2), ("one", 2.1))}
V1 = dict(fix_targets=["future", "maybe", "not", "should", "three", "one"], admitted={})
UNION = dict(fix_targets=["future", "maybe", "must", "not", "should", "three", "one"])
OPTIONS = M.arm_options(V1, UNION)
TIMING = dict(sentence_seconds={"go": .3}, annotated={"not": .15, "three": .1, "one": .1, "home": .9}, ratio=.39, trimmed_over_annotated=2.9375,
              floor=.1668, ceiling=.4671, gap=.1668, default_seconds=.2336)
FRACTIONS = dict(entries={"go": (.3, .6), "three": (.2, .8), "one": (.25, .75)}, all=(.275, .65))
BUNDLE = dict(model=dict(timing=TIMING), plan_model=dict(timing=TIMING), duration=dict(intercept=-.083, slope=.3691), fractions=FRACTIONS)
RES = dict(r10=VOCAB, vocab=VOCAB, options=OPTIONS)
GR = cg.gap_ratio(TIMING)


# ---- T*: the library ----------------------------------------------------------------------------------------------------------------

def test_the_constants_are_the_derivations():
    assert (TFL.CAP_RATIO, TFL.FLOOR_FRACTION, TFL.SINGLE_FRACTION, TFL.CORE_MARGIN, TFL.FPS) == (1.75, .365, 1., .1, 24)


def test_core_frames_are_the_compositions_fraction_window():
    from signtranslator.generation.compositional import fraction_window
    rng = np.random.default_rng(0)
    for _ in range(3000):
        sec = float(rng.uniform(.05, 4.))
        a = float(rng.uniform(0, .9))
        frac = (a, float(rng.uniform(a, 1.)))
        T = TFL.clip_frames(sec)
        w = fraction_window(types.SimpleNamespace(timestamps=range(T)), frac, .1)
        assert TFL.core_frames(sec, frac) == w["hi"] - w["lo"] + 1, (sec, frac)
    assert TFL.clip_frames(2.06255) == 50 and TFL.core_frames(2.06255, (.2711, .6913)) == 25      # TREE: core [12, 36]
    assert TFL.clip_frames(0.) == 1


def test_the_cap_never_lengthens_never_shortens_below_official_and_holds_its_ratio():
    rng = np.random.default_rng(1)
    for _ in range(3000):
        f0 = int(rng.integers(1, 400))
        fv = f0 + int(rng.integers(0, 2000))
        c = TFL.capped_frames(f0, fv)
        assert f0 <= c <= fv and c <= max(f0, math.ceil(1.75 * f0 - 1e-9))
        assert c == fv or c == math.ceil(1.75 * f0 - 1e-9)
    assert TFL.capped_frames(25, 129) == 44 and TFL.capped_frames(100, 175) == 175 and TFL.capped_frames(100, 176) == 175
    assert TFL.capped_frames(12, 12) == 12 and TFL.capped_frames(1, 9) == 2
    for bad in ((0, 5), (10, 9)):
        with pytest.raises(ValueError):
            TFL.capped_frames(*bad)
    with pytest.raises(ValueError):
        TFL.capped_frames(10, 20, ratio=.9)


def test_the_floor_is_the_smallest_length_that_keeps_every_core_at_its_fraction():
    rng = np.random.default_rng(2)
    for _ in range(600):
        n = int(rng.integers(1, 9))
        w = [float(x) for x in rng.uniform(.1, 1., n)]
        cores = [int(x) for x in rng.integers(3, 40, n)]
        base = int(rng.integers(1, 200))
        F = TFL.floored_frames(w, GR, cores, base)
        need = [TFL.floor_need(c, 1. if n == 1 else .365) for c in cores]
        assert F >= base and all(c >= k for c, k in zip(TFL.plan_cores(w, GR, F), need))
        if F > base:                                                    # the smallest: one frame fewer breaks a core
            assert any(c < k for c, k in zip(TFL.plan_cores(w, GR, F - 1), need))
    assert TFL.floored_frames([], GR, [], 12) == 12
    assert TFL.floor_need(25) == 10 and TFL.floor_need(1) == 1 and TFL.floor_need(13) == 5
    assert TFL.floored_frames([.8], GR, [25], 12) == 25                 # TREE alone: a single sign keeps its whole citation core
    assert TFL.floored_frames([.8], GR, [40], 12) == 40 and TFL.floored_frames([.8], GR, [25], 30) == 30
    assert TFL.floored_frames([.8], GR, [25], 12, single=.365) == 12    # at the continuous fraction it would keep 12 (0.48 >= 0.365)
    assert TFL.floor_needs([25]) == [25] and TFL.floor_needs([25, 13]) == [10, 5]
    two = TFL.floored_frames([.8, .8], GR, [25, 25], 12)                # two signs: the continuous fraction, not the whole core
    assert all(c >= 10 for c in TFL.plan_cores([.8, .8], GR, two)) and any(c < 25 for c in TFL.plan_cores([.8, .8], GR, two))
    with pytest.raises(ValueError):
        TFL.floored_frames([.5], GR, [10, 3], 12)
    with pytest.raises(ValueError):
        TFL.floored_frames([.5], GR, [10], 0)
    with pytest.raises(ValueError):
        TFL.floor_need(0)


def test_t_star_is_the_cap_then_the_floor():
    rng = np.random.default_rng(3)
    for _ in range(500):
        n = int(rng.integers(1, 7))
        w = [float(x) for x in rng.uniform(.1, 1., n)]
        cores = [int(x) for x in rng.integers(3, 40, n)]
        f0 = int(rng.integers(12, 200))
        fv = f0 + int(rng.integers(0, 600))
        star = TFL.star_frames(f0, fv, w, GR, cores)
        assert star == TFL.floored_frames(w, GR, cores, TFL.capped_frames(f0, fv)) and star >= f0
        assert star >= TFL.capped_frames(f0, fv)                       # the floor only adds frames: density never rises by it
    assert TFL.star_frames(25, 129, [.5583, .2], GR, [20, 13]) == 44    # "Here's another one.": V_t's 129 frames capped


# ---- each sentence's frames ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["I don't eat rice.", "The big dog.", "I will go home.", "I have 3 dogs at home.", "We don't cook.", "one",
                                  "We eat rice at home.", "Here is one dog."])
def test_each_sentences_record_holds_the_rule(text):
    rec = X.timing_record(text, RES, BUNDLE)
    assert X.check_timing(rec) == []
    if len(rec["words"]) == 1:                                          # a single sign: its whole core
        assert rec["frames"][X.ARM] >= rec["cores"][0]
    tv = TVR.timing_record(text, RES, BUNDLE)
    assert rec["frames"][X.BASE] == tv["forms"]["B+F+Vt"]["frames"] and rec["words"] == tv["forms"]["B+F+Vt"]["words"]
    assert rec["official"]["frames"] == tv["official"]["frames"] and rec["cores"] == X.sign_cores(rec["words"], BUNDLE, RES)
    assert rec["frames"][X.ARM] == TFL.star_frames(rec["official"]["frames"], rec["frames"][X.BASE], rec["weights"], GR, rec["cores"])


def test_the_timing_check_names_every_breach():
    rec = X.timing_record("I have 3 dogs at home.", RES, BUNDLE)
    assert X.check_timing(rec) == []
    for change, needle in ((lambda r: r["frames"].__setitem__(X.BASE, r["frames"][X.BASE] + 1), "V_t's frames"),
                           (lambda r: r["frames"].__setitem__(X.ARM, r["frames"][X.ARM] + 1), f"{X.ARM}: not the rule's"),
                           (lambda r: r["frames"].__setitem__(X.CAP_ONLY, r["frames"][X.CAP_ONLY] + 1), f"{X.CAP_ONLY}"),
                           (lambda r: r["frames"].__setitem__(X.FLOOR_ONLY, r["frames"][X.FLOOR_ONLY] + 1), f"{X.FLOOR_ONLY}: not the rule's"),
                           (lambda r: r["cores"].pop(), "differ in number"),
                           (lambda r: r["frames"].__setitem__(X.ARM, 1), "shorter than the official")):
        bad = json.loads(json.dumps(rec))
        change(bad)
        assert any(needle in m for m in X.check_timing(bad)), needle


def test_a_bundle_with_another_core_rule_is_refused():
    X.check_bundle(BUNDLE)
    for extra in (dict(activity=["go"]), dict(min_seconds={"go": .5})):
        with pytest.raises(SystemExit, match="not the composition's"):
            X.check_bundle(dict(BUNDLE, fractions=dict(FRACTIONS, **extra)))


# ---- the rule file, the constants, the pins ---------------------------------------------------------------------------------------

def declare(text: str, when: str = "2026-12-25 12:00") -> str:
    """The declaration: the status line replaced, nothing else changed."""
    head, sep, rest = text.partition("\n**Status:")
    assert sep, "the rule has one status line"
    return head + f"\n**Declared {when} UTC**" + rest[rest.index("\n"):]


def test_the_rule_is_unfinished_and_becomes_declarable_by_its_status_line_alone(tmp_path):
    text = X.RULE.read_text()
    head = text[:4000]
    if X.declared_time() is not None:                      # the declared rule: it passes its own check, and nothing else changed
        sha = hashlib.sha256(X.RULE.read_bytes()).hexdigest()
        assert X.check_declared(sha) == sha and X.declared_time() == "2026-12-25 10:40 UTC"
        assert "draft" not in head.lower() and "not yet declared" not in head.lower()
        text = text.replace(text.split("\n")[2], "**Status: DRAFT, not yet declared.** (test copy)", 1)
        head = text[:4000]
    assert "not yet declared" in head and "DRAFT" in head
    with pytest.raises(SystemExit):
        X.check_declared(hashlib.sha256(text.encode()).hexdigest())
    declared = declare(text)
    assert "draft" not in declared[:4000].lower() and "not yet declared" not in declared[:4000].lower()
    rule = tmp_path / "rule.md"
    rule.write_text(declared)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha and X.declared_time(rule) == "2026-12-25 12:00 UTC"
    with pytest.raises(SystemExit, match="TFC_DECLARED"):
        X.check_declared(None)


def test_the_rule_names_its_figures_and_pins():
    text = X.RULE.read_text()
    for figure in (X.SET_SHA, X.CHANGED_SHA, X.CAPPED_SHA, TVR.SET_SHA, TVR.CHANGED_SHA, M.SET_SHA, "−0.015 nats", "−0.03 nats", "−0.50", "−0.02",
                   "10,000", "201–232", "1.75", "1.746", "0.365", "0.3654", "9,114", "18,289", "1.236", "09c0d858", "b142e5a4", "3ccce1e3",
                   "22,163", "459", "666", "1.78", "25 frames", "137 entries", "$1.09", "duration-matched", "tree", "I053", "I054", "2× the official", "raw own", "raw blank",
                   "GPU nondeterminism aside", "13ea125"):
        assert figure in text, figure
    assert (X.NI_MARGIN, X.SPECIFIC_MARGIN, X.BLEU_MARGIN, X.SPOT_FLOOR, X.ALPHA, X.BOOT, X.CHANGED_MARGIN) == (.015, .015, .5, -.02, .025, 10000, .03)
    assert (X.LONG_RATIO, X.LONG_SHARE_MAX) == (2., .01) and X.DECISION == ("B+F+Vt*", "B+F+Vt")
    assert (X.SET_SENTENCES, X.CHANGED_SENTENCES, X.CAPPED_SENTENCES, X.PER_VIDEO) == (800, 300, 100, 2)


def test_the_pins_are_rc0_the_timed_reads_and_the_stacked_reads():
    assert X.RC0_SHA256 == "b142e5a446517d6e0359f2c2374f421d9546fa55536e18137cfe7c1c3b5d3772" and X.rc0_config()
    import rc_translate
    assert rc_translate.CANDIDATE_V2_CONFIG_SHA256 == X.RC0_SHA256
    assert X.TIMED_VERDICT[1].startswith("09c0d858") and set(X.TIMED_CACHES) == set(X.DRAWS) and all(len(v) == 64 for v in X.TIMED_CACHES.values())
    assert X.DRAWS == TVR.DRAWS and sorted(sum(map(list, X.PODS.values()), [])) == list(X.DRAWS) and [len(d) for d in X.PODS.values()] == [7, 7, 6, 6, 6]
    assert X.CACHE_PARTS == ("stacked", "timed", "extra") and X.PREFIX.endswith("round20/timing-floor-cap-read")
    assert len({X.SET_SALT, X.CHANGED_SALT, X.CAPPED_SALT, TVR.SET_SALT, TVR.CHANGED_SALT, M.SET_SALT}) == 6
    for name in ("SET_SHA", "CHANGED_SHA", "CAPPED_SHA"):
        assert len(getattr(X, name)) == 64


def test_another_rc0_file_is_refused(tmp_path):
    c = json.loads((ROOT / X.RC0_FILE).read_text())
    for change in (lambda c: c["finger_filter"].__setitem__("hz", 6.), lambda c: c["timed_vocabulary"].__setitem__("empty_density", 1.3),
                   lambda c: c["switch"].__setitem__("decision", ["B+F+V", "B"])):
        bad = json.loads(json.dumps(c))
        change(bad)
        p = tmp_path / "c.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            X.rc0_config(p)


# ---- hygiene: what the read may open ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    f"{R20}/timed-vocab-read/verdict.json", f"{R20}/timed-vocab-read/draws/draw201/run-draw201.json", f"{R20}/timed-vocab-read/inputs/plan.json",
    f"{R20}/timed-vocab-read/inputs/entries.json", f"{R20}/timed-vocab-read/logs/x.log", f"{R20}/timed-vocab-read/partial/r/draw201/run-draw201.json",
    f"{R20}/timed-vocab-read/smoke/r/plan.json", f"{R20}/timed-vocab-read/caches/draw233/index.json",
    f"{R20}/timed-vocab-read/caches/draw201/shard-0-of-4.json", f"{R20}/timed-vocab-read/caches/draw201-r1/index.json",
    f"{R20}/stacked-read/verdict.json", f"{R20}/stacked-read/draws/draw201/run-draw201.json", f"{R20}/stacked-read/caches/draw233/index.json",
    f"{R20}/modality-read/verdict.json", f"{R20}/modality-read/caches/draw201/index.json", f"{R20}/reserve.json", "acquisition/x/reserve/y.json",
    f"{R20}/w5-variants/w5-verdict.json", "acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/devtest_1000_0.MOV",
])
def test_the_store_refuses_every_outcome_and_held_back_key(key):
    assert not X.allowed(key)


@pytest.mark.parametrize("key", [
    f"{R20}/stacked-read/caches/draw201/index.json", f"{R20}/stacked-read/caches/draw232/states/ab-s3.npz", X.STACKED_ENTRIES[0], S.SET_KEY,
    f"{R20}/timed-vocab-read/caches/draw201/index.json", f"{R20}/timed-vocab-read/caches/draw232/states/ab-s3.npz", TVR.SET_KEY, TVR.CHANGED_KEY,
    X.TIMED_EXTRA[0], M.SET_KEY, M.GATE_V1[0], M.GATE_V2[0], G.D20[0], M.C20[0], G.RATER_EXPORT[0], f"{X.PREFIX}/draws/draw201/control.json",
    M.FLORES_DEVTEST[0], G.R10[0], X.OPENASL[0], S.A10_SHARD[0], S.A10_CACHE[0],
])
def test_the_store_allows_the_reads_inputs(key):
    assert X.allowed(key)


def test_the_guarded_store_refuses_reads_and_writes_outside(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    inner.put(f"{TVR.PREFIX}/verdict.json", b"{}")
    store = X.Store(inner)
    for fn in (lambda: store.get(f"{TVR.PREFIX}/verdict.json"), lambda: store.exists(f"{TVR.PREFIX}/verdict.json"),
               lambda: store.list(f"{TVR.PREFIX}/draws/"), lambda: store.put(f"{TVR.PREFIX}/caches/draw201/index.json", b"{}"),
               lambda: store.put(f"{R20}/x.json", b"{}")):
        with pytest.raises(SystemExit):
            fn()
    store.put(f"{X.PREFIX}/inputs/x.json", b"1")
    assert store.get(f"{X.PREFIX}/inputs/x.json") == b"1"


# ---- the sets ------------------------------------------------------------------------------------------------------------------

def oasl(vid, yid, text, split="train"):
    return {"vid": vid, "yid": yid, "raw-text": text, "split": split}


def test_the_exclusions_add_both_timed_sets(monkeypatch):
    monkeypatch.setattr(TVR, "exclusions", lambda store: ({"d20": {"x"}}, {"Y"}))
    bodies = {TVR.SET_SHA: dict(records=[dict(text=f"natural {i}") for i in range(800)]),
              TVR.CHANGED_SHA: dict(records=[dict(text=f"changed {i}") for i in range(370)])}
    monkeypatch.setattr(G, "pinned", lambda store, pin: json.dumps(bodies[pin[1]]).encode())
    texts, videos = X.exclusions(None)
    assert len(texts["timed-natural"]) == 800 and len(texts["timed-changed"]) == 370 and videos == {"Y"} and texts["d20"] == {"x"}
    bodies[TVR.CHANGED_SHA]["records"].pop()
    with pytest.raises(SystemExit, match="not 370"):
        X.exclusions(None)


def test_the_three_strata_are_disjoint_hashed_and_selected_by_text_only():
    rows = [oasl(f"v{i}", f"y{i % 40}", t) for i, t in enumerate(["I don't eat rice.", "The big dog.", "I have 3 dogs at home.", "We eat rice.",
                                                                    "Here is one dog.", "We don't cook."] * 400)]
    memo = X.timing_memo(RES, BUNDLE)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", 30)
        mp.setattr(X, "CHANGED_SENTENCES", 12)
        mp.setattr(X, "CAPPED_SENTENCES", 5)
        nat, ch, cap, counts = X.draw_strata(rows, memo)
    assert (len(nat), len(ch), len(cap)) == (30, 12, 5)
    ids = [r["vid"] for r in nat + ch + cap]
    assert len(ids) == len(set(ids))
    assert all(X.star_changes(memo(r["raw-text"])) for r in ch) and all(X.cap_binds(memo(r["raw-text"])) for r in cap)
    keys = [hashlib.sha256(f"{X.SET_SALT}|{r['vid']}".encode()).hexdigest() for r in nat]
    assert keys == sorted(keys)


# ---- reads: copied only where the frames are the source's -----------------------------------------------------------------------

def sent(fv, fa, ff, fc, words=("go",)):
    return dict(words=list(words), frames={X.BASE: fv, X.ARM: fa, X.FLOOR_ONLY: ff, X.CAP_ONLY: fc})


def test_copies_follow_the_frames():
    ss = [sent(100, 100, 100, 100), sent(100, 120, 120, 100), sent(300, 175, 300, 175), sent(300, 180, 310, 175)]
    todo = X.read_plan(ss)
    assert todo[X.BASE] == [0, 1, 2, 3] and todo[X.ARM] == [1, 2, 3] and todo[X.FLOOR_ONLY] == [3] and todo[X.CAP_ONLY] == [3]
    assert [X.copy_source(s, X.FLOOR_ONLY) for s in ss] == [X.BASE, X.ARM, X.BASE, None]
    assert [X.copy_source(s, X.CAP_ONLY) for s in ss] == [X.BASE, X.BASE, X.ARM, None]
    reads = {f: [dict(own=float(i), f=f) if i in todo[f] else None for i in range(4)] for f in X.FORMS}
    full = X.fill_copies(reads, ss)
    assert full[X.ARM][0] == dict(own=0., f=X.BASE, copied_from=X.BASE) and full[X.CAP_ONLY][2] == dict(own=2., f=X.ARM, copied_from=X.ARM)
    assert all("copied_from" not in x for x in full[X.BASE])


class FakeState:
    def __init__(self, words, frames, filtered=False):
        self.words, self.timestamps, self.filtered = list(words), list(range(frames)), filtered


def fake_composition(mp, calls):
    import signtranslator.generation.composition_v2 as CV2

    def compose_at(b, res, states, words, frames, *, margin, sample_id):
        calls.append((tuple(words), frames, margin))
        return FakeState(words, frames), dict(frames=frames, fit="fitted", cores=[frames], windows=[7])
    mp.setattr(X, "compose_at", compose_at)
    mp.setattr(CV2, "finger_filter_state", lambda st, hz, order: FakeState(st.words, len(st.timestamps), True))
    mp.setattr(S, "blank_of", lambda template, frames: FakeState([], frames))


def test_compose_forms_filters_every_form_and_shares_equal_frames(monkeypatch):
    calls = []
    fake_composition(monkeypatch, calls)
    ss = [sent(100, 120, 120, 100), sent(50, 50, 50, 50, words=())]
    out, rec = X.compose_forms(BUNDLE, RES, {}, ss, dict(base_options=["--core-margin", "0.1"], finger=[5., 4]), None)
    assert out[X.BASE][0] is out[X.CAP_ONLY][0] and out[X.ARM][0] is out[X.FLOOR_ONLY][0] and out[X.BASE][0] is not out[X.ARM][0]
    assert all(out[f][0].filtered for f in X.FORMS) and len(out[X.ARM][0].timestamps) == 120
    assert sorted(calls) == [(("go",), 100, .1), (("go",), 120, .1)] and rec[X.BASE][1]["empty"] and not out[X.BASE][1].words
    assert rec[X.ARM][0]["cores"] == [120] and rec[X.ARM][0]["windows"] == [7] and rec[X.BASE][1]["cores"] == rec[X.BASE][1]["windows"] == []


def test_the_reads_compose_at_records_the_rendered_cores_and_windows(monkeypatch):
    import round15_stage2 as r2
    import round20_lib
    parts = dict(cores=[FakeState(["go"], 11), FakeState(["home"], 13)])
    monkeypatch.setattr(round20_lib, "cached_material", lambda job, states, cores, rule: dict(parts=parts))
    monkeypatch.setattr(r2, "render_form", lambda material, job, ref, model, **kw: (FakeState(job["words"], round(ref * 24)),
                                                                                       dict(frames=round(ref * 24), fit="fitted", cores=[20, 30])))
    st, fp = X.compose_at(BUNDLE, RES, {}, ["go", "home"], 60, margin=.1, sample_id="x")
    assert fp == dict(frames=60, fit="fitted", cores=[20, 30], windows=[11, 13]) and len(st.timestamps) == 60


# ---- entries, caches -----------------------------------------------------------------------------------------------------------

RECORDS = [dict(id=f"s{i}", text=t, video=f"y{i // 2}", stratum="natural")
           for i, t in enumerate(["I don't eat rice.", "The big dog.", "I will go home.", "I have 3 dogs at home.", "We don't cook.",
                                  "Here is one dog."] * 4)]


def entries_for(records, cached=None):
    payload, extra = X.entries_payload(records, RES, BUNDLE, cached if cached is not None else {"stacked": {"go": 1.2}, "timed": {"home": 1.5}},
                                       smoke=False)
    return dict(payload, _sha256="E"), extra


def test_entries_list_every_word_and_the_extra_only_what_both_stored_parts_lack():
    payload, extra = entries_for(RECORDS[:6])
    assert {"go", "home"} <= set(payload["entries"]) and not {"go", "home"} & set(extra["entries"])
    assert set(extra["entries"]) == set(payload["entries"]) - {"go", "home"} and all(X.check_timing(s) == [] for s in payload["sentences"])
    assert payload["sets"] == {s: X.pin_of(s)[1] for s in X.STRATA} and payload["timed_extra_sha256"] == X.TIMED_EXTRA[1]
    with pytest.raises(SystemExit, match="other seconds"):
        entries_for(RECORDS[:6], {"stacked": {"go": 2.}, "timed": {}})


def cache(entries, draw=201, samples=16, **kw):
    settings = dict(mix_key=G.R10[0], mix_sha256=G.R10[1], checkpoint_key=G.W14B[0], generator_mix_sha256=G.R14B[1],
                    recognizer_run="sign-recognizer-v3d", guidance=1.5, part_temperature=dict(body=1.1), draw=draw, samples=samples)
    settings.update(kw)
    return dict(settings=settings, entries=[dict(entry=e) for e in entries])


def test_a_draws_three_cache_parts_share_the_recipe_and_split_the_entries():
    parts = dict(stacked=cache(["go"]), timed=cache(["home"], entries_file=X.TIMED_EXTRA[1]), extra=cache(["dog"]))
    assert X.cache_misses(parts, 201, ["go", "home", "dog"]) == []
    for part, bad, needed in (("timed", cache(["home"]), ["home"]), ("timed", cache(["home"], draw=202, entries_file=X.TIMED_EXTRA[1]), ["home"]),
                              ("extra", cache(["home"]), ["home"]), ("extra", cache(["dog"], guidance=2.), ["dog"]),
                              ("timed", cache(["home"], samples=8, entries_file=X.TIMED_EXTRA[1]), ["home"]), ("extra", cache(["dog"]), ["rice"])):
        assert X.cache_misses(dict(parts, **{part: bad}), 201, needed), (part, needed)
    assert X.cache_misses(dict(parts, extra=cache(["dog"], samples=4)), 201, ["dog"], smoke=True) == []
    assert X.cache_misses(dict(stacked=parts["stacked"], extra=parts["extra"]), 201, ["go"])


def timed_index(draw=201, n=X.TIMED_EXTRA_COUNT, **kw):
    c = cache([f"e{i}" for i in range(n)], draw=draw, entries_file=X.TIMED_EXTRA[1])
    c["settings"].update(kw)
    for r in c["entries"]:
        r["chosen"] = {"4": {}, "8": {}, "16": {}}
    return c


def test_a_reused_timed_cache_must_be_the_pinned_complete_one(tmp_path, monkeypatch):
    assert X.timed_complete(timed_index(), 201) == [] and X.timed_complete(timed_index(), 202)
    assert X.timed_complete(timed_index(n=352), 201) and X.timed_complete(timed_index(entries_file="0" * 64), 201)
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = X.Store(DirectoryStore(tmp_path / "s"))
    monkeypatch.setattr(TVR, "stored_caches", lambda st, draws: {str(k): dict(stacked="s") for k in draws})
    body = json.dumps(timed_index()).encode()
    store._store.put(X.timed_key(201), body)
    with pytest.raises(SystemExit, match="pinned timed extra cache"):
        X.stored_caches(store, [201])
    monkeypatch.setitem(X.TIMED_CACHES, 201, hashlib.sha256(body).hexdigest())
    assert X.stored_caches(store, [201]) == {"201": dict(stacked="s", timed=hashlib.sha256(body).hexdigest())}
    with pytest.raises(SystemExit, match="not stored"):
        X.stored_caches(store, [202])


def test_the_sampling_path_change_refuses_the_plan(monkeypatch):
    monkeypatch.setattr(TVR, "sampling_path_misses", lambda root=None: ["scripts/round20_word_cache.py"])
    with pytest.raises(SystemExit, match="reuse does not hold"):
        X.make_plan(None)


# ---- the control ---------------------------------------------------------------------------------------------------------------

def plan_for():
    return dict(kind="timing-floor-cap-read-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"], finger=[5.0, 4],
                forms=list(X.FORMS), caches={str(k): dict(stacked=f"{k:064d}"[-64:], timed=X.TIMED_CACHES[k]) for k in X.DRAWS},
                draws=list(X.DRAWS), sets={s: X.pin_of(s)[1] for s in X.STRATA}, preconditions=dict(length=dict(passes=True)), _sha256="P")


def shard_for(k, entries, plan, **kw):
    rows = []
    for s in entries["sentences"]:
        t = dict(own=.3, deranged=.2, blank_own=.2, tokens=10, hypothesis="h", recall=.5, recall_mismatched=.1, wrist={})
        forms = {}
        for f in X.FORMS:
            x = dict(t, frames=s["frames"][f], words=s["words"], fit="fitted", windows=list(s["cores"]),
                     cores=TFL.plan_cores(s["weights"], s["gap_ratio"], s["frames"][f]) if s["words"] else [])
            src = X.copy_source(s, f)
            if src:
                x["copied_from"] = src
            forms[f] = x
        rows.append(dict(id=s["id"], stratum=s["stratum"], official_frames=s["official"]["frames"], forms=forms))
    c = cache([], draw=k)["settings"]
    caches = dict(stacked=dict(draw=k, samples=16, recipe=c, sha256=plan["caches"][str(k)]["stacked"]),
                  timed=dict(draw=k, samples=16, recipe=c, sha256=plan["caches"][str(k)]["timed"], entries_file=X.TIMED_EXTRA[1]),
                  extra=dict(draw=k, samples=16, recipe=c, sha256="x", key=f"{X.PREFIX}/caches/draw{k}/index.json",
                             entries_listed=G.canonical_sha256(sorted(entries["extra"]))))
    out = dict(plan_sha256="P", entries_sha256="E", forms=list(X.FORMS), draw=k, sets={s: X.pin_of(s)[1] for s in X.STRATA}, rows=rows,
               caches=caches)
    out.update(kw)
    return out


def test_the_control_checks_structure_only():
    plan, (entries, _) = plan_for(), entries_for(RECORDS[:6])
    changed = next(i for i, s in enumerate(entries["sentences"]) if X.star_changes(s))
    same = next(i for i, s in enumerate(entries["sentences"]) if not X.star_changes(s))
    good = shard_for(201, entries, plan)
    assert X.control_rows(good, plan, entries, draw=201) == []
    for change, needle in (
            (lambda b: b["rows"][0]["forms"][X.ARM].__setitem__("words", ["eat"]), "other words"),
            (lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("frames", 33), "entries list's frames"),
            (lambda b: b["rows"][0]["forms"][X.BASE].__setitem__("blank_own", None), "likelihood"),
            (lambda b: b["rows"][0].__setitem__("official_frames", 1), "official frames"),
            (lambda b: b["caches"]["timed"].__setitem__("sha256", "0" * 64), "timed cache is not the plan's"),
            (lambda b: b["caches"]["timed"].__setitem__("entries_file", "0" * 64), "timed read's extra list"),
            (lambda b: b["caches"]["extra"].__setitem__("key", f"{X.PREFIX}/smoke/x/index.json"), "caches/draw<K>"),
            (lambda b: b["caches"]["extra"].__setitem__("entries_listed", "0" * 64), "exactly the entries list's extra"),
            (lambda b: b["caches"]["stacked"].__setitem__("samples", 4), "stacked cache"),
            (lambda b: b.__setitem__("rows", b["rows"][::-1]), "in order"),
            (lambda b: b["rows"][same]["forms"][X.ARM].pop("copied_from"), "copied where"),
            (lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("copied_from", X.BASE), "copied where"),
            (lambda b: b["rows"][same]["forms"][X.ARM].__setitem__("own", .9), "copied reads"),
            (lambda b: b["rows"][0]["forms"].pop(X.CAP_ONLY), "a form missing")):
        bad = json.loads(json.dumps(good))
        change(bad)
        assert any(needle in m for m in X.control_rows(bad, plan, entries, draw=201)), needle
    assert X.control_rows(dict(good, sets=dict(good["sets"], capped="o")), plan, entries, draw=201)
    assert X.control_rows(good, plan, dict(entries, rule=dict(entries["rule"], cap_ratio=2.)), draw=201)
    assert X.control_rows(good, plan, entries, draw=233)
    e2 = json.loads(json.dumps(entries))
    e2["sentences"][changed]["frames"][X.ARM] += 1
    sh = json.loads(json.dumps(good))
    sh["rows"][changed]["forms"][X.ARM]["frames"] += 1
    assert any("rule's frames" in m for m in X.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201))


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

WRIST = {"raw": {"pooled": 1.66, "left": 1.72, "right": 1.59}, "3hz": {"pooled": 1.26, "left": 1.34, "right": 1.18}}   # RC0 on OpenASL: two outside
N_NAT, N_CH, N_CAP = 40, 24, 8
ALL = ([dict(id=f"n{i}", text=f"we go home now {i}", video=f"y{i // 2}", stratum="natural") for i in range(N_NAT)]
       + [dict(id=f"c{i}", text=f"they cook rice {i}", video=f"z{i // 2}", stratum="changed") for i in range(N_CH)]
       + [dict(id=f"k{i}", text=f"one two three {i}", video=f"w{i // 2}", stratum="capped") for i in range(N_CAP)])


def changed_row(i, r):
    return r["stratum"] != "natural" or i % 5 == 0


def draws(delta=0., changed_delta=0., spot=0., spec=0., bleu_bad=False, wrist=0., long=0, seed=0, frames_at=None, blank_drift=0., sentence_sd=0.,
          blank_shift=0.):
    """{draw: shard}: T* shifted by ``delta`` (``changed_delta`` more on the changed stratum) over RC0 on the sentences it changes (every
    fifth natural one, every changed and capped one; elsewhere the states, so the reads, are equal); its wrist readings by ``wrist`` there;
    ``long`` natural sentences where T* runs over twice the official length; ``sentence_sd``: a fixed per-sentence effect of T*."""
    rng = np.random.default_rng(seed)
    fixed = np.random.default_rng(seed + 99).normal(0, sentence_sd, len(ALL))
    out = {}
    for k in X.DRAWS:
        rows = []
        dk = rng.normal() * .004
        for i, r in enumerate(ALL):
            ch = changed_row(i, r)
            own0 = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            fr = {}
            for f in X.FORMS:
                t = ch and f in (X.ARM, X.FLOOR_ONLY) or (r["stratum"] == "capped" and f == X.CAP_ONLY)
                own = own0 + ((delta + fixed[i] + (changed_delta if r["stratum"] == "changed" else 0.) + rng.normal() * .002) if t else 0.)
                frames = 100 + i + (12 if t else 0) - (30 if r["stratum"] == "capped" and f in (X.ARM, X.CAP_ONLY) else 0)
                if f == X.ARM and i < long:
                    frames = 250
                fr[f] = dict(own=own, deranged=own - .1 - (spec if t else 0.), blank_own=.2 + ((blank_shift - .01) if t else 0.) + blank_drift * k, tokens=10, frames=frames,
                             recall=.5 + (spot if t else 0.) + rng.normal() * .01, recall_mismatched=.1,
                             wrist={rate: {side: v + ((wrist - .01) if t else 0.) for side, v in sides.items()} for rate, sides in WRIST.items()},
                             hypothesis="zzz qqq" if (t and bleu_bad) else " ".join(r["text"].split()[:4]), words=["go"])
            rows.append(dict(id=r["id"], stratum=r["stratum"], official_frames=100, forms=fr))
        if frames_at == k:
            rows[2]["forms"][X.ARM]["frames"] = 999
        out[k] = dict(kind="timing-floor-cap-read-draw", draw=k, smoke=False, rows=rows, plan_sha256="P", entries_sha256="E",
                      caches=dict(extra=dict(entries_file="X")))
    return out


def controls(shards, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, plan_sha256="P"), **kw) for k in shards}


def decide(mod=None, boot=200, shards=None, ctl=None, **kw):
    mod = mod or X
    shards = shards or draws(**kw)
    ctl = ctl if ctl is not None else controls(shards)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", N_NAT)
        mp.setattr(mod, "CHANGED_SENTENCES", N_CH)
        mp.setattr(mod, "CAPPED_SENTENCES", N_CAP)
        return mod.verdict(plan_for(), shards, ctl, ALL, {}, declared=DECLARED, boot=boot, entries_sha256="E", extra_sha256="X")


def test_non_inferiority_adopts_and_superiority_is_reported():
    o = decide(delta=-.015)                                             # its blank 0.01 lower: margin -0.005
    assert not o["void"] and o["adopted"] and not o["primary"]["superior"] and o["primary"]["likelihood_margin"]["draws"] == 32
    assert o["primary"]["arm"] == X.ARM and o["primary"]["base"] == X.BASE and o["primary"]["sentences"] == N_NAT
    o = decide(delta=.05)
    assert o["adopted"] and o["primary"]["superior"] and "superior" in o["outcome"]
    o = decide(delta=-.2)
    assert not o["adopted"] and not o["primary"]["checks"]["non_inferior"] and "fails" in o["outcome"]


@pytest.mark.parametrize("kw,check", [
    (dict(spot=-.3), "spotting_guard"), (dict(spec=-.2), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"), (dict(wrist=.5), "wrist_floor"),
    (dict(changed_delta=-.2), "changed_subset"),
])
def test_each_guard_alone_blocks_adoption_and_superiority(kw, check):
    o = decide(delta=.05, **kw)
    assert o["primary"]["checks"][check] is False and not o["adopted"] and o["primary"]["superior"] is False
    assert "length_guard" not in o["primary"]["checks"] and o["preconditions_met_before_reading"]["length_on_the_read"]["passes"]
    assert all(v for c, v in o["primary"]["checks"].items() if c != check), o["primary"]["checks"]


def test_the_changed_subset_reads_both_strata_and_the_capped_stratum_is_report_only():
    o = decide(delta=0., changed_delta=-.1)
    sub = o["primary"]["changed_subset"]
    assert sub["sentences"] == N_CH + N_NAT // 5 == o["subsets"]["changed"] and o["subsets"]["capped"] == N_CAP
    assert sub["likelihood_margin"]["difference"] == pytest.approx(-.1 * N_CH / (N_CH + N_NAT // 5) + .01, abs=.005)
    assert o["primary"]["checks"]["non_inferior"] and "raw_own" in sub and "raw_blank" in sub and "raw_own" in o["primary"]
    assert o["report_only"]["capped: B+F+Vt* against B+F+Vt"]["sentences"] == N_CAP and o["subsets"]["cap_binds"] == N_CAP
    assert decide(delta=0., changed_delta=-.02)["primary"]["checks"]["changed_subset"]


def test_the_length_precondition_refuses_before_any_read(monkeypatch):
    def rec(f0, fv, fa):
        return dict(official=dict(frames=f0), frames={X.BASE: fv, X.ARM: fa, X.FLOOR_ONLY: fa, X.CAP_ONLY: fv})
    ok = [rec(100, 100, 100)] * 199 + [rec(100, 250, 120)]
    assert X.length_precondition(ok)["passes"] and X.check_precondition(ok)["arm"] == 0.
    assert X.length_precondition([rec(100, 250, 210)] + [rec(100, 100, 100)] * 199)["passes"]            # 0.5%, as RC0's: allowed
    bad = [rec(100, 100, 210)] + [rec(100, 100, 100)] * 199                                                # T* 0.5%, RC0 0%
    with pytest.raises(SystemExit, match="length precondition"):
        X.check_precondition(bad)
    monkeypatch.setattr(TVR, "sampling_path_misses", lambda root=None: [])
    monkeypatch.setattr(M, "gates", lambda store: (None, None, dict(fix_targets_sha256="u")))
    monkeypatch.setattr(X, "stored_caches", lambda store, draws: {})
    monkeypatch.setattr(X, "natural_timing", lambda store: bad)
    with pytest.raises(SystemExit, match="length precondition"):
        X.make_plan(None)
    assert X.make_plan(None, smoke=True)["preconditions"] is None
    monkeypatch.setattr(X, "natural_timing", lambda store: ok)
    assert X.make_plan(None)["preconditions"]["length"]["passes"]
    with pytest.raises(SystemExit, match="length precondition"):
        decide(long=2)


def test_the_changed_subset_reports_raw_own_and_blank_by_direction_and_says_when_the_blank_carries_it():
    o = decide(delta=-.005)
    r = o["changed_subset_raw"]
    assert r["floor_lengthened"]["sentences"] + r["cap_shortened"]["sentences"] == o["primary"]["changed_subset"]["sentences"]
    assert r["cap_shortened"]["sentences"] == 0 and "raw_own" in r["floor_lengthened"] and not r["rests_on_blank"]
    o = decide(delta=0., blank_shift=-.03)                               # own unchanged, blank 0.04 lower: the margin rests on the blank
    assert o["adopted"] and o["changed_subset_raw"]["rests_on_blank"] and "rests partly on the blank" in o["outcome"]
    assert o["changed_subset_raw"]["excess"] == pytest.approx(.04, abs=.002)
    o = decide(delta=.05)
    assert "superior on the duration-matched margin" in o["outcome"]


def test_the_floor_check_catches_an_unfloored_record_even_when_the_rule_is_patched(monkeypatch):
    text = next(r["text"] for r in RECORDS if (lambda t: t["frames"][X.FLOOR_ONLY] != t["frames"][X.BASE] and len(t["words"]) > 1)(
        X.timing_record(r["text"], RES, BUNDLE)))
    monkeypatch.setattr(TFL, "floored_frames", lambda w, g, c, base, *a, **k: base)
    rec = X.timing_record(text, RES, BUNDLE)
    assert X.check_timing(rec) == [f"{X.ARM}: a core below its floor"]


def test_the_length_guard_counts_the_natural_set_against_rc0():
    shards = draws()
    assert X.length_guard(shards, list(range(N_NAT))) == dict(arm=0., base=0., limit=.01, passes=True)
    g = X.length_guard(draws(long=1), list(range(N_NAT)))
    assert g["arm"] == pytest.approx(1 / N_NAT) and not g["passes"]                 # 2.5% > 1%
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "LONG_SHARE_MAX", .05)
        assert not X.length_guard(draws(long=1), list(range(N_NAT)))["passes"]       # more than RC0's 0
    lr = X.length_read(shards, list(range(N_NAT)))
    assert set(lr) == set(X.FORMS) and lr[X.BASE]["long_share"] == 0.


def test_the_wrist_floor_reads_t_star_against_rc0():
    o = decide(delta=.01)
    w = o["primary"]["wrist"]
    assert not w["base_inside"] and w["passes"] and w["arm"]["raw"]["pooled"] < w["base"]["raw"]["pooled"]


def test_void_reasons_and_refusals():
    sh = draws()
    o = decide(shards=sh, ctl={**controls(sh), 201: dict(controls(sh)[201], reproduced=False)})
    assert o["void"] and not o["adopted"] and "control did not hold" in o["void_reasons"][0]
    assert decide(shards=draws(frames_at=205))["void"]
    sh = draws()
    sh[203]["rows"][0]["forms"][X.BASE]["blank_own"] += .01
    assert any("another environment" in r for r in decide(shards=sh)["void_reasons"])
    sh = draws()
    sh[203]["rows"][0]["stratum"] = "changed"
    assert decide(shards=sh)["void"]
    sh = draws()
    assert decide(shards=sh, ctl=controls(sh, smoke=True))["void"]
    with pytest.raises(SystemExit, match="not the declared"):
        decide(shards=sh, ctl=controls(sh, rule_sha256="b" * 64))
    with pytest.raises(SystemExit, match="not this code"):
        decide(shards=sh, ctl=controls(sh, code_digest="c" * 64))
    del sh[232]
    with pytest.raises(SystemExit, match="not final"):
        decide(shards=sh, ctl=controls(sh))


def test_the_verdict_refuses_another_bootstrap_and_writes_once(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    st = X.Store(DirectoryStore(tmp_path / "s"))
    monkeypatch.setattr(X, "open_store", lambda spec: st)
    args = types.SimpleNamespace(declared_sha=DECLARED, bootstrap=200, store="x", prefix=X.PREFIX, output_file=str(tmp_path / "v.json"))
    with pytest.raises(SystemExit, match="10000"):
        X.run_verdict(args)
    args.bootstrap = X.BOOT
    st.put(f"{X.PREFIX}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="write-once"):
        X.run_verdict(args)


# ---- preflight, uploads ----------------------------------------------------------------------------------------------------------

def test_preflight_keeps_first_reads_and_a_void_stops_every_pod(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    st = X.Store(DirectoryStore(tmp_path / "s"))
    place = dict(gpu="NVIDIA L40S")
    base = X.PREFIX
    assert X.check_rerun(st, base, 0, "d", place, None, tmp_path) == list(X.PODS[0])
    st.put(f"{base}/partial/20261225T000000Zp0/draw201/run-draw201.json", b"{}")
    with pytest.raises(SystemExit, match="first read stands"):
        X.check_rerun(st, base, 0, "d", place, "cause", tmp_path)
    assert 201 not in X.check_rerun(st, base, 0, "d", place, "cause", tmp_path, recover=("partial/20261225T000000Zp0/draw201",))
    st.put(f"{base}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="outside"):
        X.check_rerun(st, base, 0, "d", place, "cause", tmp_path)


def test_uploads_commit_each_draw_with_its_control_last():
    rels = sorted(["draw201/control.json", "draw201/run-draw201.json", "verdict.json", "draw201/recovered-from.json"], key=M.upload_rank)
    assert rels == ["draw201/recovered-from.json", "draw201/run-draw201.json", "draw201/control.json", "verdict.json"]


SMOKE_MANIFEST = [dict(corpus=G.H2S, partition=part, signer_component=sig, sign=f"m{i}", text=t) for i, (part, sig, t) in enumerate([
    ("train", "c04", "dog"), ("val", "c01", "We don't cook."), ("train", "c02", "I don't eat rice."), ("train", "c02", "The big dog."),
    ("train", "c02", "I have 3 dogs at home."), ("train", "c02", "Here is one dog."), ("train", "c02", "big dog"),
    ("train", "c02", "I have three dogs."), ("train", "c02", "The dog is one."), ("train", "c02", "We don't cook."), ("train", "c02", "It is not one."),
    ("train", "c02", "eat"), ("train", "c02", "go")])]


def smoke_ok(mod) -> bool:
    got = [x["text"] for x in mod.smoke_texts(dict(RES, manifest=dict(records=SMOKE_MANIFEST)), BUNDLE)]
    return got == ["I don't eat rice.", "I have 3 dogs at home.", "Here is one dog.", "big dog", "I have three dogs.", "We don't cook.", "eat"]


def precondition_refuses_inputs(mod, tmp: Path) -> bool:
    """``inputs`` refuses before writing the set file when the length precondition fails, and passes when it holds."""
    import parent_controls as PC
    body = json.dumps(dict(records=[dict(text="a"), dict(text="b")])).encode()

    class St:
        def exists(self, key):
            return False
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PC, "check_gpu", lambda gpu: None)
        mp.setattr(mod, "rc0_config", lambda: {})
        mp.setattr(mod, "open_store", lambda spec: St())
        mp.setattr(mod, "build_sets", lambda store: {s_: body for s_ in X.STRATA})
        mp.setattr(mod, "pin_of", lambda s_: (f"k/{s_}", hashlib.sha256(body).hexdigest(), 2))
        mp.setattr(mod, "resources", lambda store: RES)
        mp.setattr(S, "bundle", lambda store, res: BUNDLE)
        mp.setattr(mod, "code_digest", lambda: "d")
        for long, ok in ((210, False), (100, True)):
            mp.setattr(mod, "timing_record", lambda t, res, b, long=long: dict(official=dict(frames=100), frames={X.BASE: 100, X.ARM: long,
                                                                                                              X.FLOOR_ONLY: long, X.CAP_ONLY: 100}))
            out = tmp / f"set-{long}.json"
            args = types.SimpleNamespace(expect_gpu="x", store="x", set_file=str(out), upload_set=False)
            if ok:
                assert mod.run_inputs(args) == 0 and out.exists()
            else:
                assert refuses(lambda: mod.run_inputs(args), "length precondition") and not out.exists()
    return True


def natural_only(mod) -> bool:
    recs = [dict(text="n1", stratum="natural"), dict(text="c1", stratum="changed"), dict(text="k1", stratum="capped"), dict(text="n2", stratum="natural")]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "resources", lambda store: RES)
        mp.setattr(S, "bundle", lambda store, res: BUNDLE)
        mp.setattr(mod, "load_records", lambda store: recs)
        mp.setattr(mod, "timing_record", lambda t, res, b: t)
        return mod.natural_timing(None) == ["n1", "n2"]


def test_the_smoke_takes_c02_train_the_cap_binding_and_a_single_entry_sentence():
    assert smoke_ok(X)


def test_inputs_refuse_on_a_failed_length_precondition(tmp_path):
    assert precondition_refuses_inputs(X, tmp_path)


def test_the_plans_precondition_reads_the_natural_set_only():
    assert natural_only(X)


def test_the_blank_statement_needs_the_blank_to_fall():
    fell = decide(delta=0., blank_shift=-.03)["changed_subset_raw"]                # own 0, blank -0.04: the margin gain is the blank's
    rose = decide(delta=.05, blank_shift=.02)["changed_subset_raw"]                # own +0.05, blank +0.01: both rose
    assert fell["rests_on_blank"] and fell["excess"] == pytest.approx(.04, abs=.002)
    assert not rose["rests_on_blank"] and rose["excess"] > .015 and rose["blank_drop"] < 0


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
    ('bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN)', 'bleu_guard=True'),
    ('spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR)', 'spotting_guard=True'),
    ('sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN)', 'sentence_specific=True'),
    ('                  wrist_floor=wrist["passes"])', '                  wrist_floor=True)'),
    ('    wrist = S.wrist_floor(wrist_means(shards, base, idx), wrist_means(shards, arm, idx))',
     '    wrist = S.wrist_floor(wrist_means(shards, base, idx), wrist_means(shards, base, idx))'),
    ('    lik = diff("margin")', '    lik = diff("own")'),
    ('DECISION = (ARM, BASE)', 'DECISION = (FLOOR_ONLY, BASE)'),
    ('    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)', '    sub["passes"] = True'),
    ('    sub = margin_only(shards, records, *DECISION, idx["changed"], boot=boot)', '    sub = margin_only(shards, records, *DECISION, idx["natural"], boot=boot)'),
    ('                passes=bool(share[ARM] <= LONG_SHARE_MAX and share[ARM] <= share[BASE]))', '                passes=True)'),
    ('    if not (long["passes"] and ((plan.get("preconditions") or {}).get("length") or {}).get("passes")):', '    if False:'),
    ('                passes=bool(arm <= LONG_SHARE_MAX and arm <= base))', '                passes=True)'),
    ('    preconditions = None if smoke else dict(length=check_precondition(natural_timing(store)))', '    preconditions = None'),
    ('                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,',
     '                superior=bool(True and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,'),
    ('    primary = dict(primary, checks=checks, passes=all(checks.values()), superior=bool(all(checks.values()) and',
     '    primary = dict(primary, checks=checks, passes=all(checks.values()), superior=bool(True and'),
    ('        if any(c < k for c, k in zip(cores, TFL.floor_needs(rec["cores"]))):', '        if False:'),
    ('            elif x.get("cores") != (TFL.plan_cores(want["weights"], want["gap_ratio"], x["frames"]) if want["words"] else []):', '            elif False:'),
    ('            if x.get("windows") != list(want["cores"]):', '            if False:'),
    ('                         rests_on_blank=bool(blank < 0 and own - blank > BLANK_EXCESS),   # the blank fell, and by more than own',
     '                         rests_on_blank=False,'),
    ('                         rests_on_blank=bool(blank < 0 and own - blank > BLANK_EXCESS),   # the blank fell, and by more than own',
     '                         rests_on_blank=bool(own - blank > BLANK_EXCESS),'),
    ('        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text"):\n            rec = timing_record',
     '        if r.get("corpus") == G.H2S and r.get("text"):\n            rec = timing_record'),
    ('            if single is None and len(rec["words"]) == 1 and star_changes(rec):', '            if single is None and len(rec["words"]) <= 2 and star_changes(rec):'),
    ('            if cap is None and cap_binds(rec):', '            if cap is None and False:'),
    ('    for item in first + [cap, single]:', '    for item in first + [cap]:'),
    ('    check_precondition([timing_record(r["text"], res, b) for r in json.loads(sets["natural"])["records"]])', '    pass'),
    ('    return [timing_record(r["text"], res, b) for r in load_records(store) if r["stratum"] == "natural"]',
     '    return [timing_record(r["text"], res, b) for r in load_records(store)]'),
    ('    adopted = primary["passes"]', '    adopted = primary["checks"]["non_inferior"]'),
    ('                changed=[i for i, r in enumerate(rows) if r["stratum"] == "changed" or (r["stratum"] == "natural" and fr(r, ARM) != fr(r, BASE))],',
     '                changed=[i for i, r in enumerate(rows) if r["stratum"] != "natural" or fr(r, ARM) != fr(r, BASE)],'),
    ('            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for x, y in zip(blank, first[1]) for a, b in zip(x, y)):', '            if False:'),
    ('            if frames != first[2]:', '            if False:'),
    ('        if c.get("reproduced") is not True:', '        if False:'),
    ('    if present and digests != {code_digest()}:', '    if False:'),
    ('    if "reserve" in key.lower():\n        return False\n', ''),
    ('            return int(m.group(1)) in DRAWS', '            return True'),
    ('    return key in exact or key.startswith(prefixes)', '    return True'),
    ('    if settings["timed"].get("entries_file") != TIMED_EXTRA[1]:', '    if False:'),
    ('                misses.append(f"{sorted(held[p] & held[q])[0]}: in two cache parts")', '                pass'),
    ('            if x.get("frames") != want["frames"][f]:', '            if False:'),
    ('            if x.get("words") != want["words"]:', '            if False:'),
    ('            if x_copied(forms[f]) != src:', '            if False:'),
    ('            elif src is not None and any(forms[f].get(k) != forms[src].get(k) for k in READ_KEYS):', '            elif False:'),
    ('        for m in check_timing(want):', '        for m in []:'),
    ('    if fr[form] == fr[BASE]:\n        return BASE', '    if fr[form] == fr[BASE] and form != ARM:\n        return BASE'),
    ('    if form != ARM and fr[form] == fr[ARM]:', '    if fr[form] == fr[ARM]:'),
    ('    if fr[BASE] != TVL.timed_frames(off["frames"], off["n"], off["w"], rec["n"], rec["w"], same=same):', '    if False:'),
    ('        if fr[f] != x:', '        if False:'),
    ('        if hashlib.sha256(raw).hexdigest() != TIMED_CACHES[k]:', '        if False:'),
]
LIBRARY_MUTANTS = [
    ('    return min(frames_vt, max(frames0, math.ceil(float(ratio) * frames0 - 1e-9)))', '    return frames_vt'),
    ('    return max(1, math.ceil(float(fraction) * int(core) - 1e-9))', '    return max(1, math.floor(float(fraction) * int(core)))'),
    ('        if all(c >= n for c, n in zip(plan_cores(weights, gap_ratio, F), need)):', '        if True:'),
    ('    for F in range(base, base + MAX_SEARCH):', '    for F in range(1, base + MAX_SEARCH):'),
    ('    return floored_frames(weights, gap_ratio, cores, capped_frames(frames0, frames_vt, ratio), fraction)',
     '    return capped_frames(frames0, floored_frames(weights, gap_ratio, cores, frames_vt, fraction), ratio)'),
    ('    lo = max(0, int(math.ceil((a * D - margin) * fps - 1e-9)))', '    lo = max(0, int(math.floor((a * D - margin) * fps)))'),
    ('    return max(int(round(float(seconds) * fps)), 1)', '    return max(int(math.ceil(float(seconds) * fps)), 1)'),
    ('CAP_RATIO = 1.75', 'CAP_RATIO = 2.0'),
    ('FLOOR_FRACTION = .365', 'FLOOR_FRACTION = .3'),
    ('    return [floor_need(c, single if len(cores) == 1 else fraction) for c in cores]', '    return [floor_need(c, fraction) for c in cores]'),
    ('SINGLE_FRACTION = 1.', 'SINGLE_FRACTION = .365'),
]


def battery(mod) -> bool:
    """The decision, the guards, hygiene, the cache parts, the control and the copies, on a module built from source."""
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "code_digest", X.code_digest)
            mp.setattr(mod, "rule_sha256", X.rule_sha256)
            o = decide(mod, delta=.01)
            assert o["adopted"] and o["primary"]["arm"] == "B+F+Vt*"
            for kw, check in ((dict(spot=-.3), "spotting_guard"), (dict(spec=-.2), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"),
                              (dict(wrist=.5), "wrist_floor"), (dict(changed_delta=-.2), "changed_subset")):
                o = decide(mod, delta=.05, **kw)
                assert not o["adopted"] and not o["primary"]["checks"][check] and o["primary"]["superior"] is False, check
                assert o["report_only"]["natural: B+F+Vt+floor against B+F+Vt"]["superior"] is False or check == "changed_subset", check
            assert refuses(lambda: decide(mod, long=2), "length precondition")
            o = decide(mod, delta=0., blank_shift=-.03)
            assert o["changed_subset_raw"]["rests_on_blank"] and "rests partly" in o["outcome"]
            assert not decide(mod, delta=-.005)["changed_subset_raw"]["rests_on_blank"]
            assert not decide(mod, delta=.05, blank_shift=.02)["changed_subset_raw"]["rests_on_blank"]
            assert smoke_ok(mod) and natural_only(mod)
            import tempfile as tf
            with tf.TemporaryDirectory() as t:
                assert precondition_refuses_inputs(mod, Path(t))
            o = decide(mod, delta=.01, changed_delta=-.1)
            assert o["primary"]["changed_subset"]["sentences"] == N_CH + N_NAT // 5
            assert not decide(mod, delta=-.2)["adopted"]
            o = decide(mod, shards=draws(delta=-.09, sentence_sd=.2))      # the point above -0.015, the bound below
            assert o["primary"]["likelihood_margin"]["difference"] > -.015 and not o["primary"]["checks"]["non_inferior"]
            sh = draws()
            assert decide(mod, shards=sh, ctl={**controls(sh), 201: dict(controls(sh)[201], reproduced=False)})["void"]
            assert decide(mod, shards=draws(frames_at=205))["void"]
            sh = draws()
            sh[203]["rows"][0]["forms"][X.BASE]["blank_own"] += .01
            assert decide(mod, shards=sh)["void"]
            assert refuses(lambda: decide(mod, shards=draws(), ctl=controls(draws(), code_digest="c" * 64)), "not this code")
            for key in (f"{R20}/reserve.json", "acquisition/x/reserve/y.json", f"{TVR.PREFIX}/verdict.json", f"{TVR.PREFIX}/caches/draw233/index.json",
                        f"{S.PREFIX}/caches/draw233/index.json", f"{R20}/w5-variants/w5-verdict.json"):
                assert not mod.allowed(key), key
            parts = dict(stacked=cache(["go"]), timed=cache(["home"], entries_file=X.TIMED_EXTRA[1]), extra=cache(["dog"]))
            assert mod.cache_misses(parts, 201, ["go", "home", "dog"]) == []
            assert mod.cache_misses(dict(parts, timed=cache(["home"])), 201, ["home"])
            assert mod.cache_misses(dict(parts, extra=cache(["home"])), 201, ["home"])
            plan, (entries, _) = plan_for(), entries_for(RECORDS[:6])
            good = shard_for(201, entries, plan)
            assert mod.control_rows(good, plan, entries, draw=201) == []
            changed = next(i for i, s in enumerate(entries["sentences"]) if X.star_changes(s))
            same = next(i for i, s in enumerate(entries["sentences"]) if not X.star_changes(s))
            w = entries["sentences"][changed]
            for change in (lambda b: b["rows"][changed]["forms"][X.ARM].update(frames=33, cores=TFL.plan_cores(w["weights"], w["gap_ratio"], 33)),
                           lambda b: b["rows"][0]["forms"][X.ARM].__setitem__("words", ["eat"]),
                           lambda b: b["rows"][same]["forms"][X.ARM].pop("copied_from"),
                           lambda b: b["rows"][same]["forms"][X.ARM].__setitem__("own", .9)):
                bad = json.loads(json.dumps(good))
                change(bad)
                assert mod.control_rows(bad, plan, entries, draw=201)
            floor_only = next(i for i, s in enumerate(entries["sentences"]) if X.star_changes(s) and not X.cap_binds(s))
            flat = next(i for i, s in enumerate(entries["sentences"]) if len(set(s["frames"].values())) == 1)
            for i, forms in ((floor_only, (X.ARM, X.FLOOR_ONLY)), (flat, X.FORMS)):    # consistent copies: only the timing check sees it
                for k in range(1, 30):                     # a longer form whose cores all keep their floor: only "not the rule's frames"
                    e2, sh = json.loads(json.dumps(entries)), json.loads(json.dumps(good))
                    for f in forms:
                        e2["sentences"][i]["frames"][f] += k
                        x, w = sh["rows"][i]["forms"][f], e2["sentences"][i]
                        x.update(frames=x["frames"] + k, cores=TFL.plan_cores(w["weights"], w["gap_ratio"], x["frames"] + k) if w["words"] else [])
                    if all("rule's frames" in m or "V_t's frames" in m for m in X.check_timing(e2["sentences"][i])):
                        break
                assert mod.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201), (i, forms)
            assert not decide(mod, delta=0., blank_shift=.2)["primary"]["checks"]["non_inferior"]     # the margin, not the raw own, decides
            ss = [sent(100, 120, 120, 100), sent(300, 175, 300, 175), sent(100, 100, 100, 100)]
            assert [mod.copy_source(s, X.ARM) for s in ss] == [None, None, X.BASE]
            assert [mod.copy_source(s, X.CAP_ONLY) for s in ss] == [X.BASE, X.ARM, X.BASE]
            def lrec(f0, fv, fa):
                return dict(official=dict(frames=f0), frames={X.BASE: fv, X.ARM: fa, X.FLOOR_ONLY: fa, X.CAP_ONLY: fv})
            bad = [lrec(100, 100, 210)] + [lrec(100, 100, 100)] * 199
            assert not mod.length_precondition(bad)["passes"]
            with pytest.MonkeyPatch.context() as mq:
                mq.setattr(TVR, "sampling_path_misses", lambda root=None: [])
                mq.setattr(M, "gates", lambda store: (None, None, dict(fix_targets_sha256="u")))
                mq.setattr(mod, "stored_caches", lambda store, draws: {})
                mq.setattr(mod, "natural_timing", lambda store: bad)
                assert refuses(lambda: mod.make_plan(None), "length precondition")
            sh = json.loads(json.dumps(good))
            sh["rows"][changed]["forms"][X.ARM]["cores"] = [1] * len(sh["rows"][changed]["forms"][X.ARM]["cores"])
            assert any("rendered cores" in m for m in mod.control_rows(sh, plan, entries, draw=201))
            sh = json.loads(json.dumps(good))
            sh["rows"][changed]["forms"][X.ARM]["windows"] = [1] * len(sh["rows"][changed]["forms"][X.ARM]["windows"])
            assert any("core windows" in m for m in mod.control_rows(sh, plan, entries, draw=201))
            text = next(r["text"] for r in RECORDS if (lambda t: t["frames"][X.FLOOR_ONLY] != t["frames"][X.BASE] and len(t["words"]) > 1)(
                X.timing_record(r["text"], RES, BUNDLE)))
            with pytest.MonkeyPatch.context() as mq:
                mq.setattr(TFL, "floored_frames", lambda w, g, c, base, *a, **k: base)
                assert mod.check_timing(mod.timing_record(text, RES, BUNDLE))
            from signtranslator.data.text_motion_dataset import DirectoryStore
            import tempfile
            with tempfile.TemporaryDirectory() as t:
                st = mod.Store(DirectoryStore(Path(t)))
                mp.setattr(TVR, "stored_caches", lambda s_, d: {str(k): dict(stacked="s") for k in d})
                st._store.put(mod.timed_key(201), json.dumps(timed_index()).encode())
                assert refuses(lambda: mod.stored_caches(st, [201]), "pinned")
        return True
    except (AssertionError, SystemExit, KeyError, IndexError, TypeError, ValueError, StopIteration):
        if DEBUG:
            raise
        return False


def library_battery(lib) -> bool:
    try:
        assert lib.CAP_RATIO == 1.75 and lib.FLOOR_FRACTION == .365
        assert lib.capped_frames(25, 129) == 44 and lib.capped_frames(100, 150) == 150 and lib.capped_frames(12, 12) == 12
        assert lib.capped_frames(100, 400) == 175
        assert lib.floor_need(25) == 10 and lib.floor_need(13) == 5
        assert lib.clip_frames(2.06255) == 50 and lib.clip_frames(1.01) == 24 and lib.core_frames(2.06255, (.2711, .6913)) == 25
        assert lib.core_frames(1.0, (.31, .6)) == TFL.core_frames(1.0, (.31, .6))
        assert lib.floored_frames([.8], GR, [40], 12) == 40 and lib.floored_frames([.8], GR, [25], 30) == 30
        assert lib.floored_frames([.8, .8], GR, [25, 25], 12) == TFL.floored_frames([.8, .8], GR, [25, 25], 12)
        assert lib.floor_needs([25]) == [25] and lib.floor_needs([25, 13]) == [10, 5] and lib.SINGLE_FRACTION == 1.
        assert lib.star_frames(25, 129, [.5583, .2], GR, [20, 13]) == TFL.star_frames(25, 129, [.5583, .2], GR, [20, 13])
        assert lib.star_frames(20, 100, [.2, .2], GR, [60, 60]) == TFL.star_frames(20, 100, [.2, .2], GR, [60, 60])
        return True
    except (AssertionError, ValueError):
        return False


DEBUG = False


def module_from(source: str):
    mod = types.ModuleType("timing_floor_cap_read_mutant")
    mod.__file__ = str(ROOT / "scripts/timing_floor_cap_read.py")
    exec(compile(source, "timing_floor_cap_read_mutant", "exec"), mod.__dict__)
    return mod


def library_from(source: str):
    mod = types.ModuleType("timing_floor_cap_mutant")
    mod.__package__ = "signtranslator.generation"
    exec(compile(source, "timing_floor_cap_mutant", "exec"), mod.__dict__)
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
                   'TFC_CACHE_ONLY', '--store-key "$D/inputs/plan.json"', 'run start --prefix "$D" --run "$RUN"', 'run others --prefix "$D"',
                   '"$D/partial/$RUN"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-14400}', '--store-key "$D/inputs/entries.json"', 'TIMING-FLOOR-CAP-READ-DONE',
                   '> "$W/quiet/$name.log" 2>&1', 'BUDGET_SECONDS=${BUDGET_SECONDS:-108000}', 'case "$POD" in 0|1|2|3|4)', '--extra-cache-key',
                   'D=$O/round20/timing-floor-cap-read', 'T=scripts/timing_floor_cap_read.py', '--comp-a-job-file runpod/fleet/timing_floor_cap_read.sh'):
        assert needle in job, needle
    assert "TV_" not in job and "TIMED-VOCAB-READ-DONE" not in job and "D=$O/round20/timed-vocab-read" not in job and "make_store" not in job
    smoke = job.index("smoke-check --output-file")
    declared = job.index('[ -n "${TFC_DECLARED:-}" ] || { alert "TFC_DECLARED is not set: no declared read')
    assert smoke < declared < job.index("run preflight") < job.index('--store-key "$D/inputs/plan.json"') < job.index("run start")
    assert job.index("TFC_CACHE_ONLY:-0") < job.index('--store-key "$D/inputs/plan.json"')
    assert job.index('upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k"') > job.index('read_draw "$k"')
    assert job.count('python $T extra-prefix --draw "$k"') == 2


def test_a_rerun_of_the_cache_builds_only_the_shards_not_stored(tmp_path):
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
