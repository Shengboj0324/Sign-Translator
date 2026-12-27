"""The lexical-miss read (scripts/lexical_miss_read.py, runpod/fleet/lexical_miss_read.sh, reports/lexical_miss_rule.md, a draft until
declared): the rebinding of the meaning pack read's engine (and its restoration), the store's hygiene, the base's switch, the forms'
selections and records, the timing check, the preconditions, the natural set, the verdict's primary, guards, void and report, the rule
file and the job. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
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


def changed(i):
    return i % 2 == 0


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


def decide(boot=200, shards=None, ctl=None, plan=None, units=None, **kw):
    shards = shards or draws(**kw)
    ctl = ctl if ctl is not None else controls(shards)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", N)
        with X.bound():
            return X.verdict(plan or PLAN, shards, ctl, RECORDS, {}, declared=DECLARED, entries=stored_entries(), boot=boot,
                             entries_sha256="E", extra_sha256="X", units=units)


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

def test_the_rule_is_a_draft_until_declared_and_names_the_codes_constants():
    text = X.RULE.read_text()
    assert "DRAFT" in text.upper()[:4000]
    with pytest.raises(SystemExit):
        X.check_declared(hashlib.sha256(X.RULE.read_bytes()).hexdigest())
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
    assert [ln for ln in body.splitlines() if not ln.startswith("#")] == [ln for ln in swapped.splitlines() if not ln.startswith("#")]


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
