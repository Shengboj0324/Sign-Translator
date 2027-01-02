"""The lexical-miss read (scripts/lexical_miss_read.py, runpod/fleet/lexical_miss_read.sh, reports/lexical_miss_rule.md, a draft until
declared): the rebinding of the meaning pack read's engine (and its restoration), the store's hygiene, the base's switch, the forms'
selections and records, the timing check, the preconditions, the natural set, the verdict's primary, guards, void and report, the rule
file and the job. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import timed_vocab_read as TV  # noqa: E402
from signtranslator.generation import lexical_miss as L  # noqa: E402
from signtranslator.generation import meaning_pack as MP  # noqa: E402
from signtranslator.generation import vocabulary_expansion as VE  # noqa: E402

JOB = ROOT / "runpod/fleet/lexical_miss_read.sh"
DECLARED = "b" * 64
WORDS = dict(future=1., must=1., maybe=1., go=1.2, home=1.5, house=1., should=1., cook=1.3, rice=1., eat=1.4, big=1., dog=1.6, three=2.2,
             one=2.1, time=1.1, say=1.1, meeting=1.2, city=1.3, child=1.2, we=.9, she=.9, will=1.)
VOCAB = dict(WORDS, **{"not": 1.1})
V1 = dict(fix_targets=["future", "maybe", "not", "should", "three", "one", "time", "say"], admitted={})
UNION = dict(fix_targets=V1["fix_targets"] + ["must"])
OPTIONS = M.arm_options(V1, UNION)
TIMING = dict(sentence_seconds={"go": .3}, annotated={"not": .15, "three": .1, "one": .1, "home": .9, "time": .3}, ratio=.39,
              trimmed_over_annotated=2.9375, floor=.1668, ceiling=.4671, gap=.1668, default_seconds=.2336)
FRACTIONS = dict(entries={"go": (.3, .6), "three": (.2, .8), "one": (.25, .75)}, all=(.275, .65))
BUNDLE = dict(model=dict(timing=TIMING), plan_model=dict(timing=TIMING), duration=dict(intercept=-.083, slope=.3691), fractions=FRACTIONS)
RES = dict(r10=VOCAB, vocab=VOCAB, admitted={}, options=OPTIONS,
           pack_options={"v1": dict(OPTIONS["A"]), "union": dict(OPTIONS["A"], fix_targets=frozenset(UNION["fix_targets"]))},
           union=UNION)
TEXTS = ["She said we will go home.", "The conference was big.", "Children eat rice.", "We go home.", "She said the community will cook rice."]


@pytest.fixture(autouse=True)
def small_concept_map(monkeypatch):
    monkeypatch.setattr(L, "concept_table", lambda path=None: {"conference": "meeting", "community": "city"})


# ---- the rebinding -------------------------------------------------------------------------------------------------------------

def test_bound_rebinds_and_restores_every_name_even_on_error():
    before = {k: getattr(MPR, k) for k in list(X.NAMES) + list(X.FUNCTIONS) + ["p_changes"]}
    with X.bound() as mod:
        assert mod is MPR and MPR.PREFIX == X.PREFIX and MPR.FORMS == X.FORMS and MPR.selection is X.selection
        assert MPR.STRATA == ("natural",) and MPR.SET_SENTENCES == X.SET_SENTENCES and MPR.p_changes is X.l_changes
        assert MPR.check_timing is X.check_timing and MPR.verdict is X.verdict
    assert all(getattr(MPR, k) is v for k, v in before.items())
    with pytest.raises(RuntimeError):
        with X.bound():
            raise RuntimeError("x")
    assert all(getattr(MPR, k) is v for k, v in before.items())
    assert MPR.PREFIX.endswith("/meaning-pack-read") and MPR.FORMS == ("R", "R+P", "R+P+C", "R+P+S")


def test_the_meaning_pack_reads_own_functions_still_read_their_own_names():
    assert MPR.selection("We will go home.", RES, "R")[1] == M.selection("We will go home.", VOCAB, OPTIONS["A"])[1]
    with X.bound():
        assert MPR.selection("She said we will go home.", RES, X.ARM)[1] == X.selection("She said we will go home.", RES, X.ARM)[1]


# ---- the store ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [f"{X.MP_PREFIX}/draws/draw201/run-draw201.json", f"{X.MP_PREFIX}/inputs/plan.json",
                                 f"{X.MP_PREFIX}/inputs/entries.json", f"{X.MP_PREFIX}/caches/draw201/index.json", f"{X.MP_PREFIX}/logs/x.log",
                                 f"{X.R20}/timing-floor-cap-read/draws/draw201/run-draw201.json", f"{X.R20}/c20-reserve.json"])
def test_the_store_refuses_another_reads_outcomes(key):
    assert not X.allowed(key)
    with X.bound():
        assert not X.allowed(key) and not MPR.allowed(key)


@pytest.mark.parametrize("key", [X.MP_VERDICT[0], X.SET_KEY, f"{X.PREFIX}/draws/draw201/control.json", X.TSTAR_VERDICT[0]]
                         + [k for k, _, _ in X.MP_SETS.values()])
def test_the_store_allows_the_reads_inputs(key):
    assert X.allowed(key)


def test_the_store_writes_only_under_its_prefix(tmp_path):
    class Inner:
        def put(self, k, b):
            return k
    s = X.Store(Inner())
    assert s.put(f"{X.PREFIX}/x.json", b"{}") == f"{X.PREFIX}/x.json"
    with pytest.raises(SystemExit):
        s.put(f"{X.MP_PREFIX}/x.json", b"{}")


# ---- the base -------------------------------------------------------------------------------------------------------------------

class DictStore:
    def __init__(self, d):
        self.d = d

    def exists(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]


def verdicts(tstar=None, mp=None):
    t = json.dumps(dict(dict(kind="timing-floor-cap-read-verdict", declared_rule_sha256=X.TSTAR_RULE_SHA256, void=False, adopted=True),
                        **(tstar or {}))).encode()
    m = json.dumps(dict(dict(kind="meaning-pack-read-verdict", declared_rule_sha256=X.MP_RULE_SHA256, void=False, adopted=True),
                        **(mp or {}))).encode()
    return t, m


def test_the_base_is_rc0_v4_at_t_star_when_both_verdicts_stand(monkeypatch):
    t, m = verdicts()
    monkeypatch.setattr(X, "TSTAR_VERDICT", (X.TSTAR_VERDICT[0], hashlib.sha256(t).hexdigest()))
    monkeypatch.setattr(X, "MP_VERDICT", (X.MP_VERDICT[0], hashlib.sha256(m).hexdigest()))
    b = X.base_timing(DictStore({X.TSTAR_VERDICT[0]: t, X.MP_VERDICT[0]: m}))
    assert b["timing"] == "tstar" and b["candidate_v4_sha256"] == X.CANDIDATE_V4_SHA256
    for bad in (dict(mp=dict(adopted=False)), dict(tstar=dict(void=True)), dict(mp=dict(declared_rule_sha256="0" * 64)),
                dict(tstar=dict(kind="x"))):
        t2, m2 = verdicts(**bad)
        monkeypatch.setattr(X, "TSTAR_VERDICT", (X.TSTAR_VERDICT[0], hashlib.sha256(t2).hexdigest()))
        monkeypatch.setattr(X, "MP_VERDICT", (X.MP_VERDICT[0], hashlib.sha256(m2).hexdigest()))
        with pytest.raises(SystemExit):
            X.base_timing(DictStore({X.TSTAR_VERDICT[0]: t2, X.MP_VERDICT[0]: m2}))
    with pytest.raises(SystemExit):                                       # other bytes than the pinned verdict
        X.base_timing(DictStore({X.TSTAR_VERDICT[0]: t + b" ", X.MP_VERDICT[0]: m}))
    with pytest.raises(SystemExit):
        X.base_timing(DictStore({X.TSTAR_VERDICT[0]: t}))


def test_candidate_v4_is_the_pinned_file():
    assert X.candidate_v4_sha256() == X.CANDIDATE_V4_SHA256


# ---- selections and records ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", TEXTS)
def test_the_base_is_rc0_v4s_words_and_l_only_adds(text):
    rows, words, _ = X.selection(text, RES, X.BASE)
    want = MP.pack_selection(text, VOCAB, RES["pack_options"]["union"], modality=True)
    assert rows == want and words == VE.words_and_groups(want)[0]
    arm = X.selection(text, RES, X.ARM)[0]
    assert arm == L.map_misses(want, text, VOCAB, extra_vocab={}, targets=None)
    fixed = X.selection(text, RES, X.FIXED)[0]
    assert all(r.get("entry") in UNION["fix_targets"] for r in fixed if r.get("via") in L.VIAS)


def test_the_arm_maps_said_and_conference_and_the_fixed_arm_only_targets():
    w = {f: X.selection("She said the conference was big.", RES, f)[1] for f in X.FORMS}
    assert "say" in w[X.ARM] and "meeting" in w[X.ARM] and "say" not in w[X.BASE]
    assert "say" in w[X.FIXED] and "meeting" not in w[X.FIXED]                  # MEETING is no fix target


@pytest.mark.parametrize("text", TEXTS)
def test_records_hold_the_engines_rule_and_coverage(text):
    with X.bound():
        rec = MPR.timing_record(text, RES, BUNDLE, "tstar")
        assert X.check_timing(rec) == [] and set(rec["forms"]) == set(X.FORMS)
        assert rec["coverage"][X.ARM]["signed"] >= rec["coverage"][X.BASE]["signed"]
        assert set(rec["coverage"][X.BASE]["signed_positions"]) <= set(rec["coverage"][X.ARM]["signed_positions"])
        assert rec["forms"][X.BASE]["frames"] <= rec["forms"][X.ARM]["frames"] or rec["forms"][X.ARM]["words"] == rec["forms"][X.BASE]["words"]


def test_the_timing_check_drops_only_the_official_order_condition(monkeypatch):
    monkeypatch.setattr(X, "_MPR_CHECK_TIMING", lambda rec: [X.OFFICIAL_ORDER_MISS, "R+P+L: not the rule's frames"])
    assert X.check_timing({}) == ["R+P+L: not the rule's frames"]


# ---- preconditions -------------------------------------------------------------------------------------------------------------

def prec(base_signed, arm_signed, content=4, base_missing=(), arm_missing=(), conflicts=(0, 0), changes=True):
    def m(missing, c):
        return dict(critical=4, missing=len(missing), uncertain=0, conflicts=c, status="incomplete" if missing or c else "complete",
                    missing_items=list(missing), by_type={"modality": dict(critical=4, missing=len(missing), uncertain=0)})
    forms = {X.BASE: dict(words=["go"], groups=[None], frames=100, meaning=m(base_missing, conflicts[0])),
             X.ARM: dict(words=["go", "say"] if changes else ["go"], groups=[None] * (2 if changes else 1), frames=110,
                         meaning=m(arm_missing, conflicts[1])),
             X.FIXED: dict(words=["go"], groups=[None], frames=100, meaning=m(base_missing, conflicts[0]))}
    cov = {X.BASE: dict(content=content, signed=len(base_signed), signed_positions=list(base_signed)),
           X.ARM: dict(content=content, signed=len(arm_signed), signed_positions=list(arm_signed)),
           X.FIXED: dict(content=content, signed=len(base_signed), signed_positions=list(base_signed))}
    return dict(official=dict(frames=100), forms=forms, coverage=cov, stratum="natural")


def test_the_preconditions():
    good = [prec([0], [0, 1]), prec([0, 2], [0, 2], changes=False)]
    with X.bound():
        out = X.check_preconditions(good, [good[0]])
        assert out["coverage"]["passes"] and out["meaning"]["passes"] and out["length"]["passes"]
        for bad in ([prec([0, 1], [0])], [prec([0], [0])], [prec([0], [0, 1], base_missing=[], arm_missing=["modality:1:1"])],
                    [prec([0], [0, 1], conflicts=(0, 1))]):
            with pytest.raises(SystemExit):
                X.check_preconditions(bad + good, bad)


# ---- the natural set --------------------------------------------------------------------------------------------------------------

def oasl(vid, yid, text):
    return {"vid": vid, "yid": yid, "raw-text": text, "split": "train"}


def test_the_natural_set_caps_videos_hashes_clips_and_is_the_only_stratum(monkeypatch):
    rows = [oasl(f"c{i}", f"v{i % 4}", f"we go home {i}") for i in range(40)]
    monkeypatch.setattr(X, "SET_SENTENCES", 12)
    chosen, more = X.draw_strata(rows)
    assert more == {} and list(chosen) == ["natural"] and len(chosen["natural"]) == 12
    assert max(sum(r["yid"] == v for r in chosen["natural"]) for v in {r["yid"] for r in rows}) <= X.PER_VIDEO
    p = X.stratum_payload("natural", chosen["natural"], {})
    assert p["set"] == X.SET_NAME and "lexical-miss-read|" in p["rule"] and p["pins"]["meaning_pack_sets"] == [s for _, s, _ in X.MP_SETS.values()]
    with pytest.raises(ValueError):
        X.stratum_payload("changed", [], {})


def test_the_pool_drops_every_read_sets_clips(monkeypatch):
    monkeypatch.setattr(X, "exclusions", lambda store: ({}, set()))
    monkeypatch.setattr(X.G, "pinned", lambda store, pin: b"vid\tyid\traw-text\tsplit\nc1\tv1\twe go home now\ttrain\nc2\tv2\twe cook rice now\ttrain\n")
    monkeypatch.setattr(X, "read_clips", lambda store: {"c1"})
    rows, counts = X.pool(None)
    assert [r["vid"] for r in rows] == ["c2"] and counts["read_clip"] == 1 and counts["pool"] == 1


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

WRIST = {"raw": {"pooled": 1.66, "left": 1.72, "right": 1.59}, "3hz": {"pooled": 1.26, "left": 1.34, "right": 1.18}}
N = 60
RECORDS = [dict(id=f"n{i}", text=f"she said we go home {i}", video=f"y{i // 3}", stratum="natural") for i in range(N)]


EVERY = {"n": 2}


def changed(i):
    return i % EVERY["n"] == 0


def draws(delta=0., spot=0., spec=0., bleu_bad=False, wrist=0., seed=0, changed_delta=0.):
    rng = np.random.default_rng(seed)
    out = {}
    for k in X.DRAWS:
        rows = []
        dk = rng.normal() * .004
        for i, r in enumerate(RECORDS):
            ch = changed(i)
            own0 = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            fr = {}
            for f in X.FORMS:
                t = ch and f == X.ARM or (ch and f == X.FIXED and i % 4 == 0)
                own = own0 + ((delta + changed_delta + rng.normal() * .002) if t else 0.)
                w = ["she", "say", "go"] if t else ["she", "go"]
                fr[f] = dict(own=own, deranged=own - .1 - (spec if t else 0.), blank_own=.2 + (-.01 if t else 0.), tokens=10,
                             frames=100 + i + (12 if t else 0), recall=.5 + (spot if t else 0.) + rng.normal() * .01, recall_mismatched=.1,
                             wrist={rate: {side: v + ((wrist - .01) if t else 0.) for side, v in sides.items()} for rate, sides in WRIST.items()},
                             hypothesis="zzz qqq" if (t and bleu_bad) else "she said we go home", words=w, groups=[None] * len(w))
            rows.append(dict(id=r["id"], stratum="natural", official_frames=100, forms=fr))
        out[k] = dict(kind="lexical-miss-read-draw", draw=k, smoke=False, rows=rows, plan_sha256="P", entries_sha256="E",
                      caches=dict(extra=dict(entries_file="X")))
    return out


def controls(shards, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, plan_sha256="P"), **kw) for k in shards}


def stored_entries():
    return dict(sentences=[dict(prec([0], [0, 1] if changed(i) else [0], changes=changed(i)), id=r["id"],
                                l_vias={X.ARM: ["irregular"] if changed(i) else []}) for i, r in enumerate(RECORDS)])


PLAN = dict(base_timing=dict(timing="tstar"), _sha256="P",
            preconditions=dict(length=dict(passes=True), meaning=dict(passes=True), coverage=dict(passes=True)))


def decide(boot=200, shards=None, ctl=None, plan=None, units=None, every=2, **kw):
    EVERY["n"] = every
    shards = shards or draws(**kw)
    ctl = ctl if ctl is not None else controls(shards)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", N)
        with X.bound():
            try:
                return X.verdict(plan or PLAN, shards, ctl, RECORDS, {}, declared=DECLARED, entries=stored_entries(), boot=boot,
                                 entries_sha256="E", extra_sha256="X", units=units)
            finally:
                EVERY["n"] = 2


def test_non_inferiority_adopts_and_harm_does_not():
    o = decide(delta=-.005)
    assert not o["void"] and o["adopted"] and o["primary"]["arm"] == X.ARM and o["primary"]["base"] == X.BASE
    assert o["primary"]["sentences"] == N and o["primary"]["changed_subset"]["sentences"] == N // 2
    assert o["subsets"]["irregular_only"] == N // 2 and o["subsets"]["concept_only"] == 0
    o = decide(delta=.05)
    assert o["adopted"] and o["primary"]["superior"] and "superior" in o["outcome"]
    o = decide(delta=-.2)
    assert not o["adopted"] and "fails" in o["outcome"]


@pytest.mark.parametrize("kw,check", [(dict(spot=-.3), "spotting_guard"), (dict(bleu_bad=True), "bleu_guard"), (dict(wrist=.5), "wrist_floor"),
                                      (dict(spec=-.2), "sentence_specific")])
def test_each_guard_blocks_adoption(kw, check):
    o = decide(delta=.05, **kw)
    assert o["primary"]["checks"][check] is False and not o["adopted"]


def test_void_refusals_and_preconditions():
    shards = draws()
    o = decide(shards=shards, ctl=controls(shards, reproduced=False))
    assert o["void"] and not o["adopted"] and "not retried" in o["outcome"]
    with pytest.raises(SystemExit, match="declared"):
        decide(shards=shards, ctl=controls(shards, rule_sha256="c" * 64))
    with pytest.raises(SystemExit, match="code"):
        decide(shards=shards, ctl=controls(shards, code_digest="x"))
    with pytest.raises(SystemExit, match="precondition"):
        decide(shards=shards, plan=dict(PLAN, preconditions=dict(PLAN["preconditions"], coverage=dict(passes=False))))
    part = {k: v for k, v in shards.items() if k != X.DRAWS[-1]}
    with pytest.raises(SystemExit, match="not final"):
        decide(shards=part, ctl=controls(part))


def test_content_word_recall_is_report_only_and_paired():
    units = {f: [] for f in X.FORMS}
    for i in range(N):
        for f in X.FORMS:
            mapped = changed(i) and f == X.ARM
            us = [dict(token="she", lemma="she", alts=[], cls="name", i=0, signed=True, status="signed_exact", entry="she", via=None),
                  dict(token="said", lemma="say", alts=[], cls="verb", i=1, signed=mapped, status="signed_mapped" if mapped else "dropped_unmatched",
                       entry="say" if mapped else None, via="irregular" if mapped else None)]
            units[f].append(us)
    o = decide(units=units)
    r = o["report_only"]["content-word recall, natural (report only)"]
    assert r["L_mapped"]["arm"]["words"] == N // 2 and r["L_mapped"]["arm_minus_base"] is not None
    assert o["adopted"] == decide()["adopted"]                              # the report never decides


# ---- the rule and the job --------------------------------------------------------------------------------------------------------

def test_the_rule_is_declared_and_names_the_codes_constants(tmp_path):
    text = X.RULE.read_text()
    assert "DRAFT" not in text.upper()[:4000] and "**Declared 2026-12-27 04:05 UTC**" in text
    sha = hashlib.sha256(X.RULE.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=X.RULE) == sha                  # declared 2026-12-27 04:05 UTC
    with pytest.raises(SystemExit):
        X.check_declared("0" * 64, rule=X.RULE)
    draft = tmp_path / "rule.md"
    draft.write_text("**DRAFT: not yet declared.**\n" + text)
    with pytest.raises(SystemExit):
        X.check_declared(hashlib.sha256(draft.read_bytes()).hexdigest(), rule=draft)
    for value in (X.SET_SHA, f"{X.SET_SENTENCES:,}", "−0.015", "−0.03", "−0.50", "−0.02", "10,000"):
        assert value in text, value
    assert f"at most {X.PER_VIDEO} per video" in text


def test_the_job_is_the_meaning_pack_jobs_with_this_reads_names():
    job = JOB.read_text()
    assert "T=scripts/lexical_miss_read.py" in job and "D=$O/round20/lexical-miss-read" in job and "LEXICAL-MISS-READ-DONE" in job
    assert not re.search(r"\bMP_(PHASE|POD|DECLARED|CACHE_ONLY)", job) and "--comp-a-job-file runpod/fleet/lexical_miss_read.sh" in job
    src = (ROOT / "runpod/fleet/meaning_pack_read.sh").read_text()
    norm = lambda s: s[s.index('[ -f "${R2ENV'):]                         # noqa: E731
    swapped = (norm(src).replace("MEANING-PACK-READ-DONE", "LEXICAL-MISS-READ-DONE").replace("meaning-pack-read", "lexical-miss-read")
               .replace("meaning_pack_read", "lexical_miss_read").replace("MP_", "LM_").replace("OLM_", "OMP_"))
    body = norm(job)
    # the one difference: the budget caps each cache shard's and draw run's timeout (``within``)
    start = body.index("within() {")
    within = body[start:body.index("}\n", start) + 2]
    assert 'rem=$(( BUDGET_SECONDS - ($(date +%s) - STARTED) ))' in within
    body = body.replace(within, "").replace('"$(within "$CACHE_TIMEOUT")"', '"$CACHE_TIMEOUT"').replace('"$(within "$RUN_TIMEOUT")"', '"$RUN_TIMEOUT"')
    assert [ln for ln in body.splitlines() if not ln.startswith("#") and ln] == [ln for ln in swapped.splitlines() if not ln.startswith("#") and ln]
    assert job.count('"$(within "$CACHE_TIMEOUT")"') == 1 and job.count('"$(within "$RUN_TIMEOUT")"') == 1


def test_the_meaning_pack_read_files_are_untouched():
    pins = json.loads((ROOT / "configs/rc0/candidate_v4_code_pins.json").read_text())["files"]
    for f in ("scripts/meaning_pack_read.py", "scripts/timing_floor_cap_read.py", "scripts/timed_vocab_read.py"):
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == pins[f]


def test_the_structured_power_model_passes_a_harmless_lever_and_holds_its_level():
    clusters = [i // 3 for i in range(240)]
    changed = [int(i % 2 == 0) for i in range(240)]
    ok = X.simulate_structure(clusters=clusters, changed=changed, truth=0., sd=.05, draw_sd=.0157, spec_sd=.05, reps=40, boot=200)
    bad = X.simulate_structure(clusters=clusters, changed=changed, truth=-.1, sd=.05, draw_sd=.0157, spec_sd=.05, reps=40, boot=200)
    assert ok["joint"] > .8 and bad["changed_guard"] < .1 and ok["changed"] == 120 and ok["videos"] == 80


def test_the_committed_set_figures_agree_with_the_code():
    dry = json.loads((ROOT / "reports/lexical_miss_dry_run.json").read_text())
    assert dry["set"]["sha256"] == X.SET_SHA and dry["set"]["sentences"] == X.SET_SENTENCES and dry["set"]["per_video"] == X.PER_VIDEO
    assert dry["disjoint_all_zero"] is True and all(v["texts"] == 0 and v["clips"] == 0 for v in dry["disjoint"].values())
    assert len(dry["structure"]["clusters"]) == X.SET_SENTENCES and sum(dry["structure"]["changed"]) == dry["natural_changed"]
    power = json.loads((ROOT / "reports/lexical_miss_power.json").read_text())
    assert power["set_sha256"] == X.SET_SHA and power["sentences"] == X.SET_SENTENCES and power["reps"] == 1000 and power["boot"] == 1000


# ---- review 2026-12-27: B1, S3 ----------------------------------------------------------------------------------------------------

def test_bound_names_takes_a_partial_verdict_over_its_own():
    import functools
    part = functools.partial(X.verdict, units={})
    with X._bound_names(verdict=part):
        assert MPR.verdict is part and MPR.selection is X.selection and MPR.PREFIX == X.PREFIX
    assert MPR.verdict is not part and MPR.PREFIX.endswith("/meaning-pack-read")
    with X.bound():
        with X._bound_names(verdict=part):                                      # nested, as run_verdict does inside main
            assert MPR.verdict is part
        assert MPR.verdict is X.verdict


@pytest.mark.parametrize("text", ["We have to go home.", "She must cook rice.", "We need to eat rice.", "She said we will go home.",
                                  "We are going to cook rice."])
def test_the_base_is_the_meaning_pack_reads_own_r_plus_p(text):
    want = MPR.selection(text, RES, "R+P")                                       # the pinned read's decision arm, its own names
    got = X.selection(text, RES, X.BASE)
    assert got == want
    assert X.selection("We have to go home.", RES, X.BASE)[1].count("must") == 1   # the modality mapping on the union's targets (MUST)
    no_mod = MP.pack_selection("We have to go home.", VOCAB, RES["pack_options"]["union"], modality=False)
    v1 = MP.pack_selection("We have to go home.", VOCAB, RES["pack_options"]["v1"], modality=True)
    assert VE.words_and_groups(no_mod)[0] != got[1] if text == "We have to go home." else True
    assert "must" not in VE.words_and_groups(v1)[0]                               # gate v1's targets alone lack MUST


def test_l_changes_reads_the_decision_arm_not_the_fixed_arm():
    rec = dict(forms={X.BASE: dict(words=["go"]), X.ARM: dict(words=["go"]), X.FIXED: dict(words=["go", "say"])})
    assert not X.l_changes(rec) and X.lf_changes(rec)
    rec = dict(forms={X.BASE: dict(words=["go"]), X.ARM: dict(words=["go", "meeting"]), X.FIXED: dict(words=["go"])})
    assert X.l_changes(rec) and not X.lf_changes(rec)
    with X.bound():
        assert MPR.p_changes is X.l_changes and MPR.subset_records([dict(rec, stratum="natural")])[1]


def test_only_the_changed_subset_guard_failing_blocks_adoption():
    o = decide(delta=-.05, every=5)                                               # natural: about -0.01; changed: -0.05
    assert o["primary"]["checks"]["non_inferior"] is True
    assert o["primary"]["checks"]["changed_subset"] is False and not o["adopted"] and "fails" in o["outcome"]
    assert all(v for c, v in o["primary"]["checks"].items() if c not in ("changed_subset", "changed_subset_specific"))


# ---- end to end: every job step through main() against a local directory store ---------------------------------------------------

#: The commit whose sampling path ``TV.SAMPLING_SHA`` pins. This read (and the reads that reuse its end to end) finished with it; clean
#: retrain stage 1b's opt-in, training-only change to motion_rvq.py (fca4e7f, 2095d60, 66e74fd) makes the working tree differ, so the
#: plan now refuses there, as designed. The end to end checks the plan against the pinned files instead, with the read's own check.
PINNED_SAMPLING = "13ea125"
STAGE_1B = {"signtranslator/generation/motion_rvq.py"}


def pin_sampling_path(root: Path, monkeypatch) -> dict:
    """The sampling path rebuilt from ``PINNED_SAMPLING`` under ``root``; ``TV.sampling_path_misses`` (the real SHA-256 check) reads
    ``where["root"]`` unless given a root. Asserts the working tree differs from the pin in stage 1b's file at most, and the rebuilt tree
    in none."""
    real = TV.sampling_path_misses
    assert set(real()) <= STAGE_1B, real()
    for f in TV.SAMPLING_SHA:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(subprocess.run(["git", "show", f"{PINNED_SAMPLING}:{f}"], cwd=ROOT, capture_output=True, check=True).stdout)
    assert real(root) == []
    where = dict(root=root)
    monkeypatch.setattr(TV, "sampling_path_misses", lambda r=None: real(where["root"] if r is None else r))
    return where


def check_sampling_refusal(where: dict, plan) -> None:
    """``plan()`` (the read's plan step) refuses a changed file of the pinned sampling path, and the working tree while it differs."""
    root = where["root"]
    f = root / "signtranslator/generation/rerank.py"
    keep = f.read_bytes()
    f.write_bytes(keep + b"# changed\n")
    with pytest.raises(SystemExit, match="rerank.py is not the sampling code"):
        plan()
    f.write_bytes(keep)
    where["root"] = TV.ROOT
    try:
        for moved in TV.sampling_path_misses()[:1]:
            with pytest.raises(SystemExit, match=f"{moved} is not the sampling code"):
                plan()
    finally:
        where["root"] = root


def _e2e(tmp_path, monkeypatch, mod=None):
    """A local store and patches standing in for R2, the GPU and the instruments: composition and reads return fixed values; everything
    else (selection, timing records, preconditions, entries, plan, control, preflight, start markers, uploads, recovery, verdict) is the
    read's own code."""
    import types
    from signtranslator.data.text_motion_dataset import DirectoryStore
    import stacked_read as S
    import timing_floor_cap_read as TFC
    import vocab_gate as G
    inner = DirectoryStore(tmp_path / "s")
    store = X.Store(inner)
    sampling = pin_sampling_path(tmp_path / "pinned", monkeypatch)
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    texts = ["She said we will go home.", "The conference was big.", "Children eat rice.", "We go home.",
             "She said the community will cook rice.", "We eat rice.", "She said the dog will go home.", "The big dog eats rice."]
    records = [dict(id=f"openasl-c{i}", text=t, video=f"v{i // 2}", split="train") for i, t in enumerate(texts)]
    body = json.dumps(dict(kind="lexical-miss-read-natural-set", records=records, counts={}), indent=1, sort_keys=True).encode()
    sha = hashlib.sha256(body).hexdigest()
    names = mod or X                                       # the read whose set, names and declaration are patched
    inner.put(names.SET_KEY, body)
    for k, v in dict(SET_SHA=sha, SET_SENTENCES=len(texts)).items():
        monkeypatch.setattr(names, k, v)
        monkeypatch.setitem(names.NAMES, k, v)
    manifest = dict(records=[dict(corpus=G.H2S, partition="train", signer_component="c02", text=t, sign=f"h{i}") for i, t in enumerate(texts)])
    res = dict(RES, manifest=manifest, union=dict(UNION, fix_targets_sha256="u"))
    monkeypatch.setattr(MPR, "resources", lambda st: res)
    monkeypatch.setattr(S, "bundle", lambda st, r: BUNDLE)
    monkeypatch.setattr(TFC, "check_bundle", lambda b: None)
    monkeypatch.setattr(X, "base_timing", lambda st, declared=None: dict(timing="tstar", rc0="rc0-candidate-v4"))
    monkeypatch.setattr(names, "check_declared", lambda sha_, rule=None: sha_)
    held = {"stacked": {"go": 1.2, "home": 1.5}, "timed": {"rice": 1.}}
    monkeypatch.setattr(MPR, "cached_lists", lambda st: held)
    monkeypatch.setattr(MPR, "stored_caches", lambda st, ds: {str(k): dict(stacked=f"{k:064d}", timed=MPR.TIMED_CACHES[k]) for k in ds})
    monkeypatch.setattr(M, "gates", lambda st: ({}, {}, dict(fix_targets_sha256="u")))
    recipe = dict(mix_key=G.R10[0], mix_sha256=G.R10[1], checkpoint_key=G.W14B[0], generator_mix_sha256=G.R14B[1],
                  recognizer_run="sign-recognizer-v3d", guidance=1.5, part_temperature=dict(body=1.1), no_decoder_gains=False)
    extra_lists = {}

    def load(st, key, sha_):
        k = int(re.search(r"draw(\d+)", key).group(1)) if "draw" in key else 201
        smoke = "/smoke/" in key
        part = "stacked" if key.startswith(S.PREFIX) else "timed" if "timed" in key else "extra"
        entries = sorted(held[part]) if part != "extra" else extra_lists["smoke" if smoke else "read"]
        settings = dict(recipe, draw=k, samples=4 if (smoke and part == "extra") else 16,
                        entries_file=MPR.TIMED_EXTRA[1] if part == "timed" else extra_lists.get("smoke_sha" if smoke else "read_sha", "x"))
        return {}, dict(settings=settings, entries=[dict(entry=e) for e in entries])
    monkeypatch.setattr(S, "load_cache_states", load)
    monkeypatch.setattr(S, "blank_template", lambda st, m: None)

    def compose(b, r, states, sentences, plan, template):
        forms, recs = {f: [] for f in X.FORMS}, {f: [] for f in X.FORMS}
        for s in sentences:
            for f in X.FORMS:
                w = s["forms"][f]
                cores = MPR.plan_cores(w["weights"], w["groups"], s["gap_ratio"], w["frames"]) if w["words"] else []
                forms[f].append(None)
                recs[f].append(dict(frames=w["frames"], fit="fitted", cores=cores, windows=list(w["cores"]), words=list(w["words"]),
                                    groups=list(w["groups"]), empty=not w["words"]))
        return forms, recs
    monkeypatch.setattr(MPR, "compose_forms", compose)
    wrist = {"raw": {"pooled": 1.6, "left": 1.7, "right": 1.5}, "3hz": {"pooled": 1.2, "left": 1.3, "right": 1.1}}

    def reads(st, forms, todo, txts, device, template, kinds):
        out = {f: [None] * len(txts) for f in X.FORMS}
        for f, idx in todo.items():
            for i in idx:
                bump = .01 if f != X.BASE else 0.
                out[f][i] = dict(hypothesis=" ".join(txts[i].lower().split()[:3]), own=.3 + bump, deranged=.2, tokens=8, blank_own=.2,
                                 recall=.5, recall_mismatched=.1, wrist=wrist)
        return out
    monkeypatch.setattr(MPR, "read_subsets", reads)
    calls = []
    monkeypatch.setattr(TFC, "run_smoke_check", lambda a: calls.append(TFC.open_store("x")) or 0)

    def main(*argv):
        return names.main(list(argv) + ["--store", "dir:unused"])
    return types.SimpleNamespace(store=store, main=main, extra_lists=extra_lists, calls=calls, texts=texts, sampling=sampling)


def test_every_job_step_runs_end_to_end_on_a_local_store(tmp_path, monkeypatch, capsys):
    run_end_to_end(tmp_path, monkeypatch, capsys, X)


def run_end_to_end(tmp_path, monkeypatch, capsys, mod):
    """Every job step of ``mod`` (this read, or a read that rebinds it) through its ``main`` on a local store; returns the verdict."""
    e = _e2e(tmp_path, monkeypatch, mod)
    DECLARED = hashlib.sha256(mod.RULE.read_bytes()).hexdigest()     # every control records the rule file's SHA-256; the verdict compares it
    w = tmp_path / "w"
    w.mkdir()
    D, P = mod.PREFIX, mod.PREFIX

    # the smoke: smoke check, entries, plan, a 4-sample extra cache, one draw, its control, its upload
    assert e.main("smoke-check", "--output-file", str(w / "sc.json")) == 0 and e.calls and e.calls[0] is e.store
    sm = w / "smoke"
    sm.mkdir()
    assert e.main("entries", "--smoke", "--output-file", str(sm / "entries.json"), "--extra-file", str(sm / "extra.json")) == 0
    e.extra_lists["smoke"] = sorted(json.loads((sm / "extra.json").read_text())["entries"])
    assert e.main("plan", "--smoke", "--output-file", str(sm / "plan.json")) == 0
    xs = f"{D}/smoke/cache-r/index.json"
    e.store._store.put(xs, b"{}")
    sha = hashlib.sha256(b"{}").hexdigest()
    assert e.main("run-draw", "--draw", "201", "--plan", str(sm / "plan.json"), "--entries", str(sm / "entries.json"), "--extra-cache-key", xs,
                  "--extra-cache-sha256", sha, "--output-dir", str(sm / "draw201"), "--device", "cpu", "--smoke") == 0
    assert e.main("control", "--draw", "201", "--plan", str(sm / "plan.json"), "--entries", str(sm / "entries.json"), "--dir",
                  str(sm / "draw201"), "--output-file", str(sm / "draw201" / "control.json"), "--smoke") == 0
    assert json.loads((sm / "draw201" / "control.json").read_text())["reproduced"] is True
    assert e.main("upload", "--out-dir", str(sm), "--prefix", f"{D}/smoke/r") == 0

    # the declared read: entries and plan stored, every pod's preflight, start, draws, controls, uploads; pod 1 recovers a seen draw
    E = w / "inputs"
    E.mkdir()
    assert e.main("entries", "--output-file", str(E / "entries.json"), "--extra-file", str(E / "extra.json"), "--store-key",
                  f"{D}/inputs/entries.json", "--extra-key", f"{D}/inputs/extra.json") == 0
    e.extra_lists["read"] = sorted(json.loads((E / "extra.json").read_text())["entries"])
    e.extra_lists["read_sha"] = hashlib.sha256((E / "extra.json").read_bytes()).hexdigest()    # the cache job records its list's SHA
    assert e.main("plan", "--output-file", str(E / "plan.json"), "--store-key", f"{D}/inputs/plan.json") == 0
    capsys.readouterr()

    def read_draw(k, out):
        assert e.main("extra-prefix", "--draw", str(k)) == 0
        folder = capsys.readouterr().out.strip().splitlines()[-1]
        e.store._store.put(f"{folder}/index.json", b"{}")           # the word-cache job writes it, through its own store
        assert e.main("run-draw", "--draw", str(k), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"), "--extra-cache-key",
                      f"{folder}/index.json", "--extra-cache-sha256", sha, "--output-dir", str(out / f"draw{k}"), "--device", "cpu") == 0

    def finish(k, out):
        assert e.main("control", "--draw", str(k), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"), "--dir",
                      str(out / f"draw{k}"), "--output-file", str(out / f"draw{k}" / "control.json"), "--void-prefix", f"{D}/void") == 0
        assert e.main("upload", "--out-dir", str(out / f"draw{k}"), "--prefix", f"{D}/draws/draw{k}") == 0

    for pod in range(5):
        run = f"20261227T00000{pod}Zp{pod}"
        out = w / run
        out.mkdir()
        assert e.main("preflight", "--declared-sha", DECLARED, "--prefix", P, "--pod", str(pod), "--out-dir", str(out), "--todo-file",
                      str(w / f"todo{pod}")) == 0
        todo = [int(x) for x in (w / f"todo{pod}").read_text().split()]
        assert todo == list(X.PODS[pod])
        assert e.main("start", "--prefix", P, "--run", run, "--out-dir", str(out)) == 0
        if pod == 1:                                       # the first run reads draw 202, then dies before its control: partial upload
            read_draw(todo[0], out)
            assert e.main("upload", "--partial", "--out-dir", str(out), "--prefix", f"{D}/partial/{run}") == 0
            (w / "log").write_text("x")
            assert e.main("upload-log", "--file", str(w / "log"), "--key", f"{D}/logs/{run}.log") == 0
            run2 = "20261227T010000Zp1"
            out2 = w / run2
            out2.mkdir()
            src = f"partial/{run}/draw{todo[0]}"
            assert e.main("preflight", "--declared-sha", DECLARED, "--prefix", P, "--pod", "1", "--out-dir", str(out2), "--todo-file",
                          str(w / "todo1b"), "--rerun-cause", "pod lost", "--recover", src) == 0
            assert todo[0] not in [int(x) for x in (w / "todo1b").read_text().split()]
            assert e.main("recover-draw", "--declared-sha", DECLARED, "--preflight-file", str(out2 / "preflight.json"), "--prefix", P,
                          "--from", src, "--draw", str(todo[0]), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"),
                          "--out-dir", str(w / "recover"), "--void-prefix", f"{D}/void") == 0
            assert e.store._store.exists(f"{D}/draws/draw{todo[0]}/control.json")
            todo, out, run = todo[1:], out2, run2
            assert e.main("start", "--prefix", P, "--run", run, "--out-dir", str(out)) == 0
        for k in todo:
            assert e.main("others", "--prefix", P, "--run", run) == 0
            read_draw(k, out)
            finish(k, out)
        (w / "log").write_text("x")
        assert e.main("upload-log", "--file", str(w / "log"), "--key", f"{D}/logs/{run}.log") == 0

    # the verdict (CPU), write-once
    v = w / "verdict"
    v.mkdir()
    code = e.main("verdict", "--declared-sha", DECLARED, "--prefix", P, "--output-file", str(v / "verdict.json"))
    out = json.loads((v / "verdict.json").read_text())
    assert code == 0 and out["void"] is False and out["kind"] == f"{mod.PROBE}-verdict" and len(out["draws_read"]) == 32, out.get("void_reasons")
    assert "content-word recall, natural (report only)" in out["report_only"] and out["primary"]["sentences"] == len(e.texts)
    assert e.main("upload", "--out-dir", str(v), "--prefix", P) == 0
    with pytest.raises(SystemExit, match="write-once"):
        e.main("verdict", "--declared-sha", DECLARED, "--prefix", P, "--output-file", str(w / "v2.json"))
    check_sampling_refusal(e.sampling, lambda: e.main("plan", "--smoke", "--output-file", str(w / "refused.json")))
    assert MPR.PREFIX.endswith("/meaning-pack-read") and MPR.verdict is not X.verdict          # restored after every step
    return out


def test_the_reads_concept_map_is_the_levers():
    assert (X.ROOT / X.CONCEPT_FILE) == L.CONCEPT_FILE and X.CONCEPT_FILE in X.EXTRA_FILES


# ---- re-review 2026-12-27 -----------------------------------------------------------------------------------------------------------

def test_only_the_changed_subset_sentence_specific_guard_failing_blocks_adoption():
    o = decide(delta=.05, spec=-.05, every=5)                                     # natural sentence-specific about -0.01; changed -0.05
    checks = o["primary"]["checks"]
    assert checks["changed_subset_specific"] is False and checks["sentence_specific"] is True and checks["changed_subset"] is True
    assert all(v for c, v in checks.items() if c != "changed_subset_specific") and not o["adopted"] and not o["primary"]["superior"]


def test_the_coverage_precondition_refuses_a_sentence_that_unsigns_a_token():
    unsigning = prec([0, 2], [0, 1, 3], content=4)                               # more signed overall, but token 2 lost
    ok = prec([0], [0, 1])
    with X.bound():
        out = X.coverage_precondition([unsigning, ok], [unsigning, ok])
        assert out["natural"]["sentences_unsigning"] == 1 and not out["natural"]["improves"] and not out["passes"]
        assert out["natural"]["arm_share"] > out["natural"]["base_share"]       # the share alone would have passed
        with pytest.raises(SystemExit, match="coverage"):
            X.check_preconditions([unsigning, ok], [unsigning, ok])


def test_the_read_passes_gate_admitted_entries_to_l(monkeypatch):
    monkeypatch.setattr(L, "concept_table", lambda path=None: {"conversation": "communication"})
    res = dict(RES, admitted={"communication": 1.4}, pack_options=dict(RES["pack_options"], union=dict(RES["pack_options"]["union"],
                                                                                                         extra_vocab={"communication": 1.4})))
    for form in (X.ARM, X.FIXED):
        assert "communication" in X.selection("We had a conversation.", res, form)[1], form
    assert "communication" not in X.selection("We had a conversation.", res, X.BASE)[1]
