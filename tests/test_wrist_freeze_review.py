"""Independent review of the wrist freeze read (reports/wrist_freeze_review.md): adversarial tests of what the read's own suite leaves
thin. The verdict's bars at their boundaries, BLEU, the project-wide wrist guard, the episode clustering, the natural-only decision,
stage B against a stage-A verdict of another rule or code, the store before stage A's go, and the declared-rule gate. Tests marked
``xfail(strict=True)`` document an open finding: they pass (and so fail as XPASS) once it is fixed, and must then lose the mark.
No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "scripts" / "wrist_comp")]
import wrist_freeze_read as WF  # noqa: E402
import fresh_baseline_read as FB  # noqa: E402
import dm70_fresh_set as F  # noqa: E402
import test_fresh_baseline_read as TFB  # noqa: E402

WR = {"raw": {"pooled": 1.6, "left": 1.7, "right": 1.5}, "3hz": {"pooled": 1.2, "left": 1.3, "right": 1.1}}
DECLARED = "D" * 64
TEST_KEY = F.FINAL_SETS["dm70-fresh-v1-test"][0]


@pytest.fixture(autouse=True)
def _restore_stage():
    yield
    WF.STAGE, WF._STAGE_A_GO, WF._DRAWS_B_DECIDED = None, False, None


def build(stage, records, *, margin=lambda i, r: -.005, wrist=-.15, right=0., draw_sd=0., seed=0, hyp=None, base_hyp=None,
          specific=0., spot=0.):
    """Shards and controls of ``stage``'s draws for ``records``: FL0.1's own likelihood is R+P+L's + ``margin(i, record)`` (+ a draw
    effect), its pooled and left raw readings R+P+L's + ``wrist``, its right raw reading R+P+L's + ``right``; hypotheses ``hyp`` (FL0.1)
    and ``base_hyp`` (every other form), each a function of the record or None (a constant)."""
    rng = np.random.default_rng(seed)
    shards = {}
    for k in WF.stage_draws():
        d = rng.normal(0, draw_sd) if draw_sd else 0.
        rows = []
        for i, r in enumerate(records):
            base = .3 + .01 * (i % 4)
            forms = {}
            for f in WF.FORMS_OF[stage]:
                fz = f == WF.FREEZE
                own = base + ((margin(i, r) + d) if fz else 0.)
                wv = wrist(i, r) if callable(wrist) else wrist
                wr = {rate: {s: v + ((wv if s in ("pooled", "left") else right) if fz and rate == "raw" else 0.)
                             for s, v in sides.items()} for rate, sides in WR.items()}
                h = (hyp(r) if (fz and hyp) else base_hyp(r) if base_hyp else "we eat rice")
                forms[f] = dict(words=["go"], groups=[None], frames=100, own=own, deranged=own - .05 - (specific if fz else 0.),
                                blank_own=.2, tokens=8, recall=.5 + ((spot(i, r) if callable(spot) else spot) if fz else 0.), recall_mismatched=.1, wrist=wr, hypothesis=h)
            rows.append(dict(id=r["id"], stratum=r["stratum"], official_frames=100, forms=forms))
        shards[k] = dict(rows=rows, plan_sha256="P")
    controls = {k: dict(reproduced=True, rule_sha256=DECLARED, code_digest=WF.code_digest(), plan_sha256="P") for k in shards}
    return shards, controls


def records_of(n, *, per_episode=3, fleurs=0):
    out = [dict(id=f"n{i}", text=TFB.NAT_TEXTS[i % len(TFB.NAT_TEXTS)], video=f"e{i // per_episode}", stratum="natural") for i in range(n)]
    out += [dict(id=f"f{i}", text=TFB.NAT_TEXTS[i % len(TFB.NAT_TEXTS)], video=f"doc{i // 2}", stratum="fleurs") for i in range(fleurs)]
    return out


def a_verdict(*, go=True, declared=DECLARED, digest=None, void=False):
    return json.dumps(dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=void, go=go, choice="go" if go else "no-go",
                           declared_rule_sha256=declared, code_digest=digest or WF.code_digest())).encode()


_GOOD = object()


def run_verdict(stage, monkeypatch, records, *, boot=400, stage_a_raw=_GOOD, **kw):
    sizes = {s: sum(r["stratum"] == s for r in records) for s in ("natural", "fleurs")}
    strata = tuple(s for s in ("natural", "fleurs") if sizes[s])
    sets = {s: (f"k{s}", "s", sizes[s]) for s in strata}
    monkeypatch.setattr(WF, "SETS_OF", {"A": sets, "B": sets})
    monkeypatch.setattr(WF, "STRATA_OF", {"A": strata, "B": strata})
    WF.configure(stage)
    shards, controls = build(stage, records, **kw)
    with WF.bound():
        return WF.verdict(dict(_sha256="P"), shards, controls, records, declared=DECLARED, entries={}, boot=boot,
                          stage_a_raw=a_verdict() if stage_a_raw is _GOOD else stage_a_raw)


# ---- stage A: the go bars are inclusive (rule section 5: >= -0.015, >= -0.02, <= -delta) -------------------------------------------

def test_stage_a_go_bars_are_inclusive_at_their_edges(monkeypatch):
    recs = records_of(12)
    v = run_verdict("A", monkeypatch, recs, margin=lambda i, r: -WF.NI_MARGIN, wrist=-WF.WRIST_DELTA["left"])
    assert v["checks"]["margin"] is True and v["checks"]["wrist_left"] is True and v["go"] is True
    v = run_verdict("A", monkeypatch, recs, margin=lambda i, r: -WF.NI_MARGIN - 1e-4)
    assert v["checks"]["margin"] is False and v["go"] is False
    v = run_verdict("A", monkeypatch, recs, spot=WF.SPOT_FLOOR - 1e-4)
    assert v["checks"]["spotting"] is False and v["go"] is False
    v = run_verdict("A", monkeypatch, recs, specific=-(WF.SPECIFIC_MARGIN + 1e-4))
    assert v["checks"]["specific"] is False and v["go"] is False


def test_stage_a_decides_on_raw_pooled_and_left_only(monkeypatch):
    v = run_verdict("A", monkeypatch, records_of(12), right=+.3)          # a right rise decides nothing at stage A (rule section 5)
    assert v["go"] is True and set(v["checks"]) == {"margin", "specific", "spotting", "wrist_pooled", "wrist_left"}


# ---- stage B: strict bars (rule section 6: "above" / "below") ------------------------------------------------------------------

def test_stage_b_bars_are_strict_at_their_edges(monkeypatch):
    recs = records_of(12)
    v = run_verdict("B", monkeypatch, recs, margin=lambda i, r: -WF.NI_MARGIN)            # no variance: the bound is the point
    assert v["figures"]["margin"]["lower_adjusted"] == pytest.approx(-WF.NI_MARGIN) and v["checks"]["primary_non_inferior"] is False
    v = run_verdict("B", monkeypatch, recs, wrist=-WF.WRIST_DELTA["left"])
    assert v["checks"]["wrist_aim_left"] is False and v["adopted"] is False


def test_stage_b_bleu_bar_refuses_a_freeze_that_loses_the_words(monkeypatch):
    v = run_verdict("B", monkeypatch, records_of(12), hyp=lambda r: "xyz qqq", base_hyp=lambda r: r["text"].lower().rstrip("."))
    assert v["figures"]["bleu"]["lower_adjusted"] < -WF.BLEU_MARGIN and v["checks"]["bleu"] is False and v["adopted"] is False


def test_stage_b_project_wide_wrist_guard_refuses_a_right_wrist_rise(monkeypatch):
    v = run_verdict("B", monkeypatch, records_of(12), right=+.3)            # right raw 1.5 inside the span; +0.3 leaves it by > delta
    assert v["checks"]["wrist_guard"] is False and v["adopted"] is False and "wrist_guard" in v["outcome"]
    assert v["checks"]["wrist_aim_pooled"] and v["checks"]["wrist_aim_left"]


def test_stage_b_bootstrap_resamples_episodes_not_captions(monkeypatch):
    """Four episodes of 30 captions whose freeze effect is shared within the episode: clustered by episode (the rule), the margin's
    bound is far below -0.015; the same data with every caption its own cluster would pass. Kills a verdict that clusters by caption."""
    effects = {"e0": -.045, "e1": .04, "e2": -.045, "e3": .042}
    recs = records_of(120, per_episode=30)
    v = run_verdict("B", monkeypatch, recs, margin=lambda i, r: effects[r["video"]], boot=2000)
    assert v["clusters"] == 4 and v["checks"]["primary_non_inferior"] is False
    flat = [dict(r, video=r["id"]) for r in recs]
    w = run_verdict("B", monkeypatch, flat, margin=lambda i, r: effects[recs[i]["video"]], boot=2000)
    assert w["checks"]["primary_non_inferior"] is True                   # the same captions, unclustered: would adopt
    assert v["figures"]["margin"]["difference"] == pytest.approx(w["figures"]["margin"]["difference"])


def test_stage_b_decides_on_the_natural_stratum_only(monkeypatch):
    """FLEURS is report only: a freeze that collapses on FLEURS still adopts on natural, and one that fails on natural does not adopt
    because FLEURS is good."""
    recs = records_of(12, fleurs=12)
    v = run_verdict("B", monkeypatch, recs, margin=lambda i, r: -.3 if r["stratum"] == "fleurs" else -.005)
    assert v["adopted"] is True and v["sentences"] == 24
    v = run_verdict("B", monkeypatch, recs, margin=lambda i, r: -.3 if r["stratum"] == "natural" else .0)
    assert v["adopted"] is False


@pytest.mark.parametrize("raw, why", [(lambda: a_verdict(declared="E" * 64), "another rule"), (lambda: a_verdict(digest="x" * 64), "other code"),
                                      (lambda: a_verdict(void=True), "void"), (lambda: None, "not stored")])
def test_stage_b_verdict_refuses_stage_a_of_another_rule_or_code(monkeypatch, raw, why):
    with pytest.raises(SystemExit, match=why):
        run_verdict("B", monkeypatch, records_of(12), stage_a_raw=raw())


# ---- the store before stage A's go -------------------------------------------------------------------------------------------

def test_stage_b_store_lists_and_reads_nothing_of_the_fresh_sets_before_go(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    inner.put(TEST_KEY, b"{}")
    WF.configure("B", inner)
    with WF.bound():
        store = FB.Store(inner)
        for call in (lambda: store.get(TEST_KEY), lambda: store.exists(TEST_KEY), lambda: store.list(f"{F.OUT_PREFIX}/"),
                     lambda: store.get(f"{FB.EXT}/states/dm70/x.npz"), lambda: store.get(FB.EXTRACTION_DONE[0])):
            with pytest.raises(SystemExit):
                call()
        with pytest.raises(SystemExit):                                     # and stage B writes only under its own prefix
            store.put(f"{WF.PREFIXES['A']}/verdict.json", b"{}")


@pytest.mark.xfail(strict=True, reason="review N1 (open): configure() opens the fresh sets on any stored go, not only one of this rule and code")
def test_stage_b_store_stays_closed_on_a_go_verdict_of_another_rule_or_code(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    inner.put(WF.STAGE_A_VERDICT_KEY, a_verdict(declared="E" * 64, digest="x" * 64))
    WF.configure("B", inner)
    assert not WF.allowed(TEST_KEY)


# ---- the declared-rule gate ---------------------------------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="review B1 (open): the undeclared rule passes check_declared (no declaration line is required)")
def test_check_declared_refuses_a_rule_without_its_declaration_line(tmp_path):
    rule = tmp_path / "rule.md"
    text = WF.RULE.read_text()
    text = "\n".join(line for line in text.splitlines() if not WF.MPR.DECLARED_LINE.match(line)) + "\n"
    rule.write_text(text)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        WF.check_declared(sha, rule=rule)


def test_check_declared_accepts_the_rule_once_declared(tmp_path):
    rule = tmp_path / "rule.md"
    body = WF.RULE.read_text()
    if WF.declared_time() is None:
        body = "**Declared 2026-12-30 00:00 UTC**\n\n" + body
    rule.write_text(body)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert WF.check_declared(sha, rule=rule) == sha and WF.declared_time(rule) == "2026-12-30 00:00 UTC"


# ---- the 15-draw fallback ---------------------------------------------------------------------------------------------------

def test_the_draws_decision_is_inclusive_at_its_limit(monkeypatch):
    exact = 4 * (WF.STAGE_B_READS_PER_DRAW * 2.2 / 3600 + WF.STAGE_B_EXTRA_ENTRIES * WF.CACHE_N / WF.CACHE_SAMPLES_PER_HOUR) + WF.SMOKE_HOURS
    assert WF.draws_decision(seconds=2.2 * 100, reads=100)["projected_busiest_hours_at_16"] == pytest.approx(exact, abs=.005)
    monkeypatch.setattr(WF, "FALLBACK_ABOVE_HOURS", exact + 1e-9)
    assert WF.draws_decision(seconds=2.2 * 100, reads=100)["draws"] == list(WF.DRAWS_B)
    monkeypatch.setattr(WF, "FALLBACK_ABOVE_HOURS", exact - 1e-6)
    assert WF.draws_decision(seconds=2.2 * 100, reads=100)["draws"] == list(WF.FALLBACK_DRAWS_B)


def test_a_smoke_with_its_fixed_start_up_time_selects_15_draws():
    """Review N2: the smoke's wall seconds (job: SMOKE_T0 before index-sha, run-draw and control, three processes, model and cache
    loading) over its ~24 reads. Even a fast pod (1.8 s per read) with 60 s of fixed time projects above 29.5 h: 15 draws."""
    reads = 4 * 6
    assert WF.draws_decision(seconds=reads * 1.8 + 60, reads=reads)["draws"] == list(WF.FALLBACK_DRAWS_B)
    assert WF.draws_decision(seconds=reads * 1.8, reads=reads)["draws"] == list(WF.DRAWS_B)


# ---- added after the review's first mutation run (survivors of the suites above) ----------------------------------------------

NOISE = np.random.default_rng(7).normal(0, 1, 60)
NOISE = NOISE - NOISE.mean()                                     # centred: the effect's mean is the stated one


def test_stage_b_spotting_guard_reads_the_lower_percentile(monkeypatch):
    """Spotting straddling the floor: its 2.5th percentile is below -0.02, its 97.5th above; the guard (one-sided, the lower) fails."""
    v = run_verdict("B", monkeypatch, records_of(60), spot=lambda i, r: -.012 + .08 * NOISE[i], boot=1000)
    lo, hi = v["figures"]["spotting"]["ci95"]
    assert lo < WF.SPOT_FLOOR < hi and v["checks"]["spotting"] is False and v["adopted"] is False


def test_stage_b_wrist_aim_reads_the_upper_bound(monkeypatch):
    """A wrist lowering whose lower bound is below -delta but whose upper bound is not: the aim (upper < -delta) fails."""
    v = run_verdict("B", monkeypatch, records_of(60), wrist=lambda i, r: -.012 + .06 * NOISE[i], boot=1000)
    w = v["figures"]["wrist"]["raw"]["left"]
    assert w["lower"] < -WF.WRIST_DELTA["left"] < w["upper"] and v["checks"]["wrist_aim_left"] is False and v["adopted"] is False


@pytest.mark.parametrize("stage", ["A", "B"])
def test_the_verdict_refuses_a_set_not_at_its_pinned_size(monkeypatch, stage):
    recs = records_of(12)
    monkeypatch.setattr(WF, "SETS_OF", {"A": {"natural": ("k", "s", 13)}, "B": {"natural": ("k", "s", 13)}})
    monkeypatch.setattr(WF, "STRATA_OF", {"A": ("natural",), "B": ("natural",)})
    WF.configure(stage)
    shards, controls = build(stage, recs)
    with WF.bound():
        with pytest.raises(SystemExit, match="pinned sizes"):
            WF.verdict(dict(_sha256="P"), shards, controls, recs, declared=DECLARED, entries={}, boot=100, stage_a_raw=a_verdict())


def test_the_draws_decision_keeps_16_draws_at_exactly_its_limit(monkeypatch):
    seconds, reads = 2.2 * 100, 100
    per_draw = WF.STAGE_B_READS_PER_DRAW * (seconds / reads) / 3600 + WF.STAGE_B_EXTRA_ENTRIES * WF.CACHE_N / WF.CACHE_SAMPLES_PER_HOUR
    monkeypatch.setattr(WF, "FALLBACK_ABOVE_HOURS", 4 * per_draw + WF.SMOKE_HOURS)        # the code's own arithmetic: equal, not above
    assert WF.draws_decision(seconds=seconds, reads=reads)["draws"] == list(WF.DRAWS_B)


def test_stage_b_declared_plan_refuses_without_the_stored_draws_decision():
    WF.configure("B")
    with pytest.raises(SystemExit, match="draws-decision"):
        WF.make_plan(None)


class _Store:
    def __init__(self, objects):
        self.objects = objects

    def exists(self, key):
        return key in self.objects

    def get(self, key):
        return self.objects[key]


@pytest.mark.parametrize("declared, digest, code", [(DECLARED, None, 0), ("E" * 64, None, 1), (DECLARED, "x" * 64, 1)])
def test_stage_a_go_checks_the_declared_rule_and_code(monkeypatch, declared, digest, code):
    import types
    monkeypatch.setattr(FB, "open_store", lambda spec, mode="read": _Store({WF.STAGE_A_VERDICT_KEY: a_verdict(declared=declared, digest=digest)}))
    WF.configure("B")
    assert WF.run_stage_a_go(types.SimpleNamespace(store="r2", declared_sha=DECLARED)) == code


def test_the_verdict_refuses_draws_read_by_other_code(monkeypatch):
    recs = records_of(12)
    monkeypatch.setattr(WF, "SETS_OF", {"A": {"natural": ("k", "s", 12)}, "B": {"natural": ("k", "s", 12)}})
    monkeypatch.setattr(WF, "STRATA_OF", {"A": ("natural",), "B": ("natural",)})
    WF.configure("A")
    shards, controls = build("A", recs)
    controls[WF.DRAWS_A[3]] = dict(controls[WF.DRAWS_A[3]], code_digest="x" * 64)
    with WF.bound():
        with pytest.raises(SystemExit, match="other code"):
            WF.verdict(dict(_sha256="P"), shards, controls, recs, declared=DECLARED, entries={}, boot=100)


def test_a_declared_verdict_reads_the_rules_resample_count(monkeypatch, tmp_path):
    import types
    monkeypatch.setattr(WF, "check_declared", lambda sha, rule=None: sha)
    WF.configure("A")
    with pytest.raises(SystemExit, match="resamples"):
        WF.run_verdict(types.SimpleNamespace(declared_sha=DECLARED, bootstrap=WF.BOOT - 1, store="r2", output_file=str(tmp_path / "v.json")))


def test_fl01_is_finger_filtered_like_rc0_v5(monkeypatch):
    """Rule section 2: the finger filter follows the freeze, as on R+P+L (RC0's output); only the official form is unfiltered."""
    import engine as ENG
    import signtranslator.generation.composition_v2 as CV
    from tests.test_transition_model import random_state
    filtered = []
    monkeypatch.setattr(WF, "_MPR_COMPOSE_AT", lambda b, r, st, words, groups, frames, margin, sample_id: (
        random_state(frames, seed=1), dict(frames=frames, fit="fitted", cores=[frames], windows=[frames])))
    monkeypatch.setattr(ENG, "compose_variant", lambda b, r, st, words, groups, frames, variant, margin, sample_id: (
        random_state(frames, seed=2), dict(frames=frames, fit="fitted", cores=[frames], window_frames=[frames], frozen_frames=2)))
    monkeypatch.setattr(CV, "finger_filter_state", lambda st, hz, order: filtered.append(st) or st)
    WF.configure("A")
    x = dict(words=["go"], groups=[None], frames=12)
    out, rec = WF.compose_forms(None, None, None, [dict(forms={WF.V5: x, WF.FREEZE: dict(x)})],
                                dict(base_options=["--core-margin", "0.1"], finger=[5., 4]), None)
    assert rec[WF.FREEZE][0]["filtered"] is True and len(filtered) == 2 and any(s is out[WF.FREEZE][0] for s in filtered)


# ---- the freeze itself: the count the control trusts agrees with what the freeze changes -----------------------------------------

def _clip(seed, still_left=False):
    from dataclasses import replace
    from tests.test_transition_model import random_state
    from signtranslator.generation import wrist_composition as WC
    clip = random_state(20, seed=seed)
    if still_left:
        body = clip.channels["body"].values.copy()
        labels = list(clip.channels["body"].labels)
        for j in ("Pelvis", "Chest") + WC.SIDE_ARM["left"]:
            body[:, labels.index(j)] = body[0, labels.index(j)]
        clip = replace(clip, channels=dict(clip.channels, body=replace(clip.channels["body"], values=body)))
    return clip


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("tau", [0., .05, .1, .3, 1e6])
def test_frozen_frame_count_is_zero_exactly_when_the_freeze_changes_nothing(seed, tau):
    """The per-draw control voids the read when FL0.1's state equals R+P+L's although frames were counted frozen, or differs although
    none was: ``frozen_margin_frames`` and ``freeze_margin_clip`` must agree on every clip (a still left arm beside a moving right one
    included)."""
    from signtranslator.generation import wrist_composition as WC
    for clip in (_clip(seed), _clip(seed, still_left=True)):
        n = WC.frozen_margin_frames(clip, 2, 17, 6, 12, {"left": tau})
        out = WC.freeze_margin_clip(clip, 2, 17, 6, 12, {"left": tau})
        assert (n == 0) == (out is clip)
        if n:
            assert WC.state_digest(out) != WC.state_digest(clip)


def test_the_freeze_keeps_invalid_entries_zero():
    from dataclasses import replace
    from signtranslator.generation import wrist_composition as WC
    clip = _clip(3)
    c = clip.channels["body"]
    labels = list(c.labels)
    valid = c.valid.copy()
    col = labels.index("LeftForearm")
    valid[3, col] = False
    values, conf, observed = c.values.copy(), c.confidence.copy(), c.observed.copy()
    values[3, col], conf[3, col], observed[3, col] = 0., 0., False
    clip = replace(clip, channels=dict(clip.channels, body=replace(c, values=values, valid=valid, confidence=conf, observed=observed)))
    out = WC.freeze_margin_clip(clip, 2, 17, 6, 12, {"left": 0.})
    assert WC.frozen_margin_frames(clip, 2, 17, 6, 12, {"left": 0.}) > 0
    assert np.all(out.channels["body"].values[3, col] == 0.)


def test_the_engine_freezes_against_the_margin_0_sign_window(monkeypatch):
    """``engine.compose_variant`` with the freeze, on stand-in planning (no bundle): the freeze's sign window is the margin-0 core and
    its margin window the margin-0.1 core; whenever it counts a frozen frame the rendered state differs from the base."""
    import types
    import engine as ENG
    from signtranslator.generation import compositional as comp
    from signtranslator.generation import wrist_composition as WC

    def sign_core(word, clip, fractions=None, margin=0., tighten=False):
        return dict(lo=6, hi=12) if margin == 0 else dict(lo=2, hi=17)

    def fitted(job, idx, model, seconds):
        n = len(job["words"])
        frames = int(round(seconds * 24))
        gap = 3
        core = (frames - gap * (n - 1)) // n
        cores = [core] * n
        cores[-1] += frames - core * n - gap * (n - 1)
        return dict(cores=cores, gaps=[gap] * (n - 1), lead=0, trail=0, frames=frames, fit="fitted")

    def cached_material(job, states, cores, rule):
        segs = [dict(cores(w, states[w]), word=w) for w in job["words"]]
        return dict(segments=segs, parts=comp.parts_from_pieces([dict(state=states[s["word"]], lo=s["lo"], hi=s["hi"]) for s in segs]))

    r2 = types.SimpleNamespace(plan_words=lambda words, pm, vocab: dict(generate=list(words), targets=list(words), weights=[1.] * len(words)),
                               sign_core=sign_core, _fitted=fitted)
    monkeypatch.setitem(sys.modules, "round15_stage2", r2)
    monkeypatch.setitem(sys.modules, "round20_lib", types.SimpleNamespace(cached_material=cached_material))
    states = {"a": _clip(5), "b": _clip(6)}
    kw = dict(margin=.1, sample_id="x")
    b, res = dict(plan_model=None, fractions=None, model=None), dict(vocab=None)
    base, _ = ENG.compose_variant(b, res, states, ["a", "b"], [None, None], 40, None, **kw)
    frozen, rec = ENG.compose_variant(b, res, states, ["a", "b"], [None, None], 40, {"freeze": {"left": 0.}}, **kw)
    want = sum(WC.frozen_margin_frames(states[w], 2, 17, 6, 12, {"left": 0.}) for w in ("a", "b"))
    assert rec["frozen_frames"] == want > 0 and len(frozen.timestamps) == len(base.timestamps) == 40
    assert WC.state_digest(frozen) != WC.state_digest(base)
