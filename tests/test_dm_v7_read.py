"""The candidate v7 read (scripts/dm_v7_read.py): the store guard of each stage, write-once puts, stage A's go, the reproduction check's
sample and comparisons, the environment comparison, the per-draw control (mutants: a copied v7 on a changed sentence, a read v7 on an
unchanged one, v7's state equal to v6's, other frames or words, no reproduction), the verdict's refusals and checks on synthetic
shards, the frozen fill lists and the audited index pin. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "wrist_comp")):
    if p not in sys.path:
        sys.path.insert(0, p)
import dm_v7_read as R  # noqa: E402
import dm70_fresh_set as F  # noqa: E402

DEV, TEST, FLEURS = (F.FINAL_SETS[s][0] for s in ("dm70-fresh-v1-dev", "dm70-fresh-v1-test", "fleurs-devtest-fresh-v1"))


@pytest.fixture(autouse=True)
def reset():
    yield
    R.STAGE, R._STAGE_A_GO = None, False


def stage(s, go=False):
    R.configure(s)
    R._STAGE_A_GO = go


# ---- the store guard ------------------------------------------------------------------------------------------------------------

def test_stage_a_opens_the_dev_set_only_of_the_fresh_sets():
    stage("A")
    assert R.allowed(DEV)
    for key in (TEST, FLEURS, f"{F.OUT_PREFIX}/extraction/states/dm70/x.npz"):
        assert not R.allowed(key)


def test_stage_a_never_opens_the_freeze_reads_stage_b():
    stage("A")
    assert R.allowed(f"{R.WF_PREFIXES['A']}/draws/draw221/run-draw221.json")
    assert not R.allowed(f"{R.WF_PREFIXES['B']}/draws/draw201/run-draw201.json")
    assert not R.allowed(f"{R.WF_PREFIXES['B']}/verdict.json")
    assert not R.allowed(f"{R.WF_PREFIXES['A']}/logs/x.log")


def test_stage_b_opens_nothing_of_the_test_set_before_stage_a_says_go():
    stage("B", go=False)
    for key in (TEST, FLEURS, f"{R.WF_PREFIXES['B']}/draws/draw201/run-draw201.json", f"{R.WF_PREFIXES['B']}/inputs/entries.json"):
        assert not R.allowed(key)
    stage("B", go=True)
    assert R.allowed(TEST) and R.allowed(FLEURS) and R.allowed(f"{R.WF_PREFIXES['B']}/draws/draw201/run-draw201.json")
    assert not R.allowed(DEV)


def test_the_bank_is_opened_under_s3_only_and_own_prefix_by_stage():
    stage("A")
    assert R.allowed("acquisition/2026-12-29-v1/dm-news-bank-v1/s3/index-audited.json")
    assert not R.allowed("acquisition/2026-12-29-v1/dm-news-bank-v1/s1/states/x.npz")
    for key in ("acquisition/2026-12-29-v1/dailymoth-70h-full/raw/x.mp4", "acquisition/2026-10-17-v1/dailymoth-70h-v1/x",
                "acquisition/2026-12-29-v1/dailymoth-train-filtered/clips/x.mp4"):
        assert not R.allowed(key)
    assert R.allowed(f"{R.PREFIXES['A']}/inputs/plan.json") and not R.allowed(f"{R.PREFIXES['B']}/inputs/plan.json")
    stage("B", go=True)
    assert R.allowed(R.STAGE_A_VERDICT_KEY)


class Mem:
    def __init__(self, d=None):
        self.d = dict(d or {})

    def get(self, k):
        return self.d[k]

    def exists(self, k):
        return k in self.d

    def put(self, k, b):
        self.d[k] = b
        return hashlib.sha256(b).hexdigest()

    def list(self, p):
        return [k for k in self.d if k.startswith(p)]


def test_store_writes_its_stage_prefix_once_and_refuses_the_rest():
    stage("A")
    s = R.Store(Mem())
    s.put(f"{R.PREFIXES['A']}/inputs/plan.json", b"x")
    s.put(f"{R.PREFIXES['A']}/inputs/plan.json", b"x")
    with pytest.raises(SystemExit):
        s.put(f"{R.PREFIXES['A']}/inputs/plan.json", b"y")
    for key in (f"{R.PREFIXES['B']}/x", f"{R.WF_PREFIXES['A']}/x", "acquisition/2026-12-29-v1/dm-news-bank-v1/s3/x"):
        with pytest.raises(SystemExit):
            s.put(key, b"x")
    with pytest.raises(SystemExit):
        s.get(TEST)


# ---- stage A's go ---------------------------------------------------------------------------------------------------------------

def verdict_bytes(**kw):
    v = dict(kind=f"{R.PROBE}-stage-a-verdict", stage="A", declared_rule_sha256="r", code_digest="c", void=False, choice="go", go=True)
    v.update(kw)
    return json.dumps(v).encode()


@pytest.mark.parametrize("kw, ok", [({}, True), (dict(go=False, choice="no-go"), False), (dict(void=True), False),
                                    (dict(declared_rule_sha256="other"), False), (dict(code_digest="other"), False),
                                    (dict(kind="wrist-freeze-read-stage-a-verdict"), False)])
def test_stage_a_go(kw, ok):
    assert R.stage_a_verdict_go(verdict_bytes(**kw), declared="r", digest="c")[0] is ok
    assert R.stage_a_verdict_go(None)[0] is False


# ---- the reproduction check -------------------------------------------------------------------------------------------------------

def test_repro_sample_is_keyed_spread_and_deterministic():
    ids = [f"s{i}" for i in range(200)]
    eps = [f"e{i % 40}" for i in range(200)]
    changed = list(range(0, 200, 2))
    a = R.repro_sample(ids, eps, changed, 201)
    assert a == R.repro_sample(ids, eps, changed, 201) and len(a) == 32 and set(a) <= set(changed)
    assert len({eps[i] for i in a}) == min(32, len({eps[i] for i in changed}))      # one per episode before any second
    assert a != R.repro_sample(ids, eps, changed, 202)
    assert R.repro_sample(ids, eps, changed[:5], 201) == sorted(changed[:5])


def reading(**kw):
    x = dict(own=-4.0, deranged=-4.5, blank_own=-4.7, hypothesis="a b.", recall=.5, recall_mismatched=0., tokens=12, frames=60,
             wrist=dict(raw=dict(pooled=1.2)))
    x.update(kw)
    return x


def test_same_reading_tolerance_and_exact_fields():
    assert R.same_reading(reading(own=-4.0 + 9e-4), reading()) == []
    assert R.same_reading(reading(own=-4.0 + 2e-3), reading())
    for k, v in (("recall", .25), ("recall_mismatched", .1), ("wrist", dict(raw=dict(pooled=1.3))), ("frames", 61), ("tokens", 13)):
        assert R.same_reading(reading(**{k: v}), reading()), k
    assert R.same_reading(reading(blank_own=None), reading())
    assert R.same_reading(reading(hypothesis="other words."), reading()) == []           # the beams are checked by beam_check


def test_beam_check_counts_flips_against_the_pre_stated_share(monkeypatch):
    refs = ["the officer said no.", "troops left the city.", "the bank raised rates."]
    old = ["officer said no.", "troops left.", "bank raised rates."]
    out = R.beam_check(list(old), old, refs)
    assert out["flips"] == 0 and out["misses"] == [] and out["corpus_bleu_difference"] == 0
    new = ["officer said.", "troops left.", "bank raised rates."]
    out = R.beam_check(new, old, refs)
    assert out["flips"] == 1 and out["misses"]                                           # identical beams required by default
    monkeypatch.setattr(R, "REPRO_MAX_FLIP_SHARE", .5)
    monkeypatch.setattr(R, "REPRO_BLEU_TOLERANCE", 100.)
    assert R.beam_check(new, old, refs)["misses"] == []
    monkeypatch.setattr(R, "REPRO_BLEU_TOLERANCE", 1e-6)
    assert R.beam_check(new, old, refs)["misses"]


def test_environment_mismatch_is_named():
    here = dict(python="3.12.16", torch="2.13.0+cu130", transformers="4.57.6", tokenizers="0.22.2", gpu="NVIDIA L40S", cudnn=91000)
    stored = dict(here)
    stored.pop("cudnn")
    assert R.environment_misses(here, stored) == []
    assert R.environment_misses(dict(here, gpu="NVIDIA A40"), stored)
    assert R.environment_misses(dict(here, torch="2.13.0+cu128"), stored)


# ---- the per-draw control ---------------------------------------------------------------------------------------------------------

def plan_of(n=4, changed=(1, 3), draw=201):
    rows = [dict(changed=i in changed, words6=["a"], words7=["a", "dm:x"] if i in changed else ["a"], frames6=50,
                 v7=dict(frames=60) if i in changed else None) for i in range(n)]
    return dict(stage="B", sentences=n, changed=list(changed), rows=rows, draws=[draw])


def shard_of(plan, draw=201, **mut):
    rows = []
    for i, r in enumerate(plan["rows"]):
        base = dict(reading(), state_sha256=f"v6-{i}", words=r["words6"])
        arm = (dict(reading(frames=60), state_sha256=f"v7-{i}", words=r["words7"], copied_from=None) if r["changed"]
               else dict(base, copied_from=R.BASE))
        rows.append(dict(id=f"s{i}", stratum="natural", forms={R.BASE: base, R.ARM: arm}))
    sh = dict(stage="B", draw=draw, reproduced=True, rows=rows)
    for i, (k, v) in mut.items():
        sh["rows"][i]["forms"][R.ARM][k] = v
    return sh


def test_control_passes_a_clean_shard():
    p = plan_of()
    assert R.control_rows(shard_of(p), p, draw=201) == []


@pytest.mark.parametrize("mut, word", [({1: ("copied_from", R.BASE)}, "copy"), ({0: ("copied_from", None)}, "unchanged"),
                                       ({3: ("state_sha256", "v6-3")}, "v6's"), ({1: ("frames", 59)}, "frames"),
                                       ({3: ("words", ["a"])}, "words")])
def test_control_mutants(mut, word):
    p = plan_of()
    sh = shard_of(p)
    for i, (k, v) in mut.items():
        sh["rows"][i]["forms"][R.ARM][k] = v
    assert any(word in m for m in R.control_rows(sh, p, draw=201))


def test_control_refuses_an_unreproduced_or_short_shard():
    p = plan_of()
    sh = dict(shard_of(p), reproduced=False)
    assert any("reproduction" in m for m in R.control_rows(sh, p, draw=201))
    sh = dict(shard_of(p), rows=shard_of(p)["rows"][:3])
    assert any("rows" in m for m in R.control_rows(sh, p, draw=201))


# ---- the frozen lists and pins ---------------------------------------------------------------------------------------------------

def test_fill_lists_are_the_frozen_ones():
    assert R.fill_digest() == R.FILL_SHA256


def test_audited_index_must_be_pinned():
    if R.AUDITED_INDEX_SHA256 is None:
        with pytest.raises(SystemExit, match="not pinned"):
            R.load_audited_index(Mem())


def test_bars_are_code_constants_not_read_from_files():
    src = (ROOT / "scripts" / "dm_v7_read.py").read_text()
    assert (R.NI_MARGIN, R.SPECIFIC_MARGIN, R.BLEU_MARGIN, R.SPOT_FLOOR) == (.015, .015, .50, -.02)
    assert "thresholds" not in src.lower()


def test_dry_run_is_stage_a_only():
    class A:
        stage, store, output_file = "B", "r2", "x"
    with pytest.raises(SystemExit, match="stage A"):
        R.run_dry_run(A())


# ---- the verdict on synthetic shards ----------------------------------------------------------------------------------------------

def synthetic(n=60, eps=12, changed_every=3, effect=.05, draws=(201, 202, 203), seed=0):
    rng = np.random.default_rng(seed)
    records = [dict(id=f"s{i}", stratum="natural", video=f"e{i % eps}", text=f"word{i} said here.") for i in range(n)]
    changed = [i for i in range(n) if i % changed_every == 0]
    shards, controls = {}, {}
    for k in draws:
        rows = []
        for i in range(n):
            base = reading(own=float(-4 + rng.normal(0, .1)), hypothesis=f"word{i} said.", recall=.5, recall_mismatched=0.,
                           wrist=dict(raw=dict(pooled=1.4, left=1.4, right=1.4), **{"3hz": dict(pooled=1.1, left=1.1, right=1.1)}))
            arm = dict(base, own=base["own"] + effect, copied_from=None) if i in changed else dict(base, copied_from=R.BASE)
            rows.append(dict(id=f"s{i}", stratum="natural", forms={R.BASE: base, R.ARM: arm}))
        shards[k] = dict(rows=rows)
        controls[k] = dict(rule_sha256="r", code_digest="c", misses=[])
    return dict(changed=changed, _sha256="p"), shards, controls, records


@pytest.fixture(autouse=True)
def fixed_digest(monkeypatch):
    monkeypatch.setattr(R, "code_digest", lambda: "c")


def test_verdict_refuses_other_rule_or_code(monkeypatch):
    monkeypatch.setattr(R, "declared_time", lambda: "2027-01-01 00:00 UTC")
    monkeypatch.setattr(R, "DRAWS", dict(R.DRAWS, A=(201, 202, 203)))
    stage("A")
    plan, shards, controls, records = synthetic()
    controls[202] = dict(controls[202], rule_sha256="other")
    with pytest.raises(SystemExit, match="another rule"):
        R.verdict(plan, shards, controls, records, declared="r", boot=200)
    plan, shards, controls, records = synthetic()
    controls[202] = dict(controls[202], code_digest="other")
    with pytest.raises(SystemExit, match="other code"):
        R.verdict(plan, shards, controls, records, declared="r", boot=200)


def test_verdict_void_on_a_control_miss_and_go_on_a_gain(monkeypatch):
    monkeypatch.setattr(R, "declared_time", lambda: "2027-01-01 00:00 UTC")
    monkeypatch.setattr(R, "DRAWS", dict(R.DRAWS, A=(201, 202, 203)))
    stage("A")
    plan, shards, controls, records = synthetic()
    v = R.verdict(plan, shards, controls, records, declared="r", boot=200)
    assert v["void"] is False and v["checks"]["changed_margin"] and v["checks"]["margin"]
    controls[201] = dict(controls[201], misses=["the reproduction check did not hold"])
    v = R.verdict(plan, shards, controls, records, declared="r", boot=200)
    assert v["void"] is True and v["go"] is False


def test_stage_b_verdict_needs_stage_a_go(monkeypatch):
    monkeypatch.setattr(R, "declared_time", lambda: "2027-01-01 00:00 UTC")
    monkeypatch.setattr(R, "DRAWS", dict(R.DRAWS, B=(201, 202, 203)))
    stage("B", go=True)
    plan, shards, controls, records = synthetic()
    with pytest.raises(SystemExit, match="stage B has no verdict"):
        R.verdict(plan, shards, controls, records, declared="r", boot=200, stage_a_raw=verdict_bytes(go=False, choice="no-go"))


def test_stage_b_harm_on_the_changed_subset_is_not_adopted(monkeypatch):
    monkeypatch.setattr(R, "declared_time", lambda: "2027-01-01 00:00 UTC")
    monkeypatch.setattr(R, "DRAWS", dict(R.DRAWS, B=(201, 202, 203)))
    stage("B", go=True)
    plan, shards, controls, records = synthetic(effect=-.2)
    v = R.verdict(plan, shards, controls, records, declared="r", boot=200, stage_a_raw=verdict_bytes())
    assert v["adopted"] is False and not v["checks"]["changed_margin"]



# ---- review fixes (2026-12-31): guard, medoid, declaration gate, refusal, checks, preconditions, pins --------------------------------

def test_fresh_baseline_prefix_is_closed_in_stage_a_and_before_go():
    key = f"{R.FB_PREFIX}/inputs/plan.json"
    stage("A")
    assert not R.allowed(key) and not R.allowed(f"{R.FB_PREFIX}/draws/draw201/run-draw201.json")
    stage("B", go=False)
    assert not R.allowed(key)
    stage("B", go=True)
    assert R.allowed(key)


def test_v7_uses_the_medoid_in_every_draw(monkeypatch):
    import rc_dm_bank as RDB
    seen = []
    monkeypatch.setattr(RDB, "add_views", lambda b, res, index, draw=0: seen.append(draw) or (b, res))
    monkeypatch.setattr(RDB, "exemplar_states", lambda index, entries, load, draw=0: seen.append(draw) or ({}, {}))
    R.bank_views({}, {}, {})
    R.bank_states(Mem(), {}, [])
    assert seen == [R.MEDOID, R.MEDOID] == [0, 0]
    src = (ROOT / "scripts" / "dm_v7_read.py").read_text()
    assert "bank_views(b, res, index, k)" not in src and "draw_instance" not in src


def declared_rule(tmp_path, line=True):
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n\n" + ("**Declared 2027-01-02 10:00 UTC**\n" if line else "**Declared: PENDING.**\n") + "body\n")
    return rule, hashlib.sha256(rule.read_bytes()).hexdigest()


def test_declared_gate(tmp_path, monkeypatch):
    rule, sha = declared_rule(tmp_path)
    monkeypatch.setattr(R, "RULE", rule)
    assert R.declared_gate(sha) == sha
    with pytest.raises(SystemExit):
        R.declared_gate("0" * 64)
    with pytest.raises(SystemExit):
        R.declared_gate(None)
    rule2, sha2 = declared_rule(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, line=False)
    monkeypatch.setattr(R, "RULE", rule2)
    with pytest.raises(SystemExit):
        R.declared_gate(sha2)


def test_the_pending_rule_refuses_plan_preflight_and_draws():
    sha = hashlib.sha256((ROOT / "reports" / "dm_v7_read_rule.md").read_bytes()).hexdigest()
    for fn, extra in ((R.run_plan, dict(output_file="x", store_key=None)), (R.run_draw, dict(draw=221, plan="x", output_dir="x", device="cpu")),
                      (R.run_preflight, dict(plan="x", draws=[221]))):
        class A_:
            stage, store, declared_sha = "A", "r2", sha
        for k, v in extra.items():
            setattr(A_, k, v)
        with pytest.raises(SystemExit):
            fn(A_())


def test_read_forms_never_reads_v7_unless_allowed(monkeypatch):
    import timed_vocab_read as TV
    monkeypatch.setattr(TV, "read_subsets", lambda *a, **k: {"ok": True})
    with pytest.raises(SystemExit, match="v6 only"):
        R.read_forms(None, {R.ARM: {}}, {R.ARM: []}, [], "cpu", None, [], arm_allowed=False)
    with pytest.raises(SystemExit):
        R.read_forms(None, {"other": {}}, {"other": []}, [], "cpu", None, [], arm_allowed=True)
    assert R.read_forms(None, {R.BASE: {}}, {R.BASE: []}, [], "cpu", None, [], arm_allowed=False) == {"ok": True}
    src = (ROOT / "scripts" / "dm_v7_read.py").read_text()
    measure = src[src.index("def run_repro_measure"):src.index("def run_compose_check")]
    assert "arm_allowed=True" not in measure and "ARM" not in measure and "words7" not in measure
    check = src[src.index("def run_compose_check"):src.index("def run_dry_run")]
    assert "read_forms" not in check and "read_subsets" not in check            # the compose check runs no reader


ENV = dict(python="3.12.16", torch="2.13.0+cu130", transformers="4.57.6", tokenizers="0.22.2", gpu="NVIDIA L40S")


def stored_of(n=4, changed=(1, 3)):
    rows = [dict(id=f"s{i}", stratum="natural", forms={R.BASE: dict(reading(), state_sha256=f"d{i}")}) for i in range(n)]
    return dict(environment=dict(ENV), rows=rows, rule_sha256=R.WF_RULE_SHA256, smoke=False, code_digest="wf", caches={})


def repro(env=ENV, stored=None, digest=lambda i: f"d{i}", read=lambda i: reading(), control=None):
    stored = stored or stored_of()
    return R.reproduction(dict(env), stored, control or dict(reproduced=True), [1, 3], [1, 3], lambda i: (digest(i), f"st{i}"),
                          lambda sts: {i: read(i) for i in sts}, [f"t{i}" for i in range(4)])


def test_reproduction_clean_and_each_miss():
    assert repro()["misses"] == []
    assert any("environment gpu" in m for m in repro(env=dict(ENV, gpu="NVIDIA A40"))["misses"])                   # V9
    assert any("digest" in m for m in repro(digest=lambda i: "other" if i == 3 else f"d{i}")["misses"])          # V10
    assert any("reproduction" in m for m in repro(read=lambda i: reading(own=-3.0) if i == 1 else reading())["misses"])   # V11
    assert any("beam" in m for m in repro(read=lambda i: reading(hypothesis="x y.") if i == 1 else reading())["misses"])
    assert repro(control=dict(reproduced=False))["misses"]


def fake_run_draw(monkeypatch, tmp_path, env=ENV):
    """run_draw with every R2 and engine step replaced: returns (status, calls to read_forms, output dir)."""
    stored = stored_of()
    plan = dict(stage="A", draws=[221], rule_sha256="r", changed=[1, 3], repro={"221": [1, 3]}, sentences=4,
                rows=[dict(words6=["a"], frames6=50, words7=["a", "dm:x"] if i in (1, 3) else ["a"], v7=dict(frames=60) if i in (1, 3) else None)
                      for i in range(4)])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    calls = []
    monkeypatch.setattr(R, "declared_gate", lambda sha: "r")
    monkeypatch.setattr(R, "code_pin_misses", lambda: [])
    monkeypatch.setattr(R, "open_store", lambda spec, st: stage(st) or Mem())
    monkeypatch.setattr(R, "stored_draw", lambda store, k: (stored, dict(reproduced=True)))
    monkeypatch.setattr(R, "engine_inputs", lambda store: ({}, {}, None))
    monkeypatch.setattr(R, "load_audited_index", lambda store: {})
    monkeypatch.setattr(R, "load_records", lambda store: [dict(id=f"s{i}", stratum="natural", text=f"t{i}", video="e") for i in range(4)])
    monkeypatch.setattr(R, "base_states", lambda store, s: {})
    monkeypatch.setattr(R, "bank_states", lambda store, index, entries: {})
    monkeypatch.setattr(R, "bank_views", lambda b, res, index: (b, res))
    monkeypatch.setattr(R, "composition", lambda store: (.1, 5., 4))
    monkeypatch.setattr(R, "sample_id", lambda i: f"sid{i}")
    monkeypatch.setattr(R, "environment", lambda: dict(env))
    monkeypatch.setattr(R, "compose", lambda b, res, states, words, frames, **kw: ((f"d{kw['sid'][3:]}" if len(words) == 1 else "v7"), "st"))

    def read_forms(store, forms, todo, texts, device, template, kinds, *, arm_allowed):
        calls.append((sorted(forms), arm_allowed))
        f = next(iter(forms))
        return {f: {i: dict(reading(frames=60) if f == R.ARM else reading()) for i in todo[f]}}
    monkeypatch.setattr(R, "read_forms", read_forms)

    class A_:
        stage, store, declared_sha, draw, device = "A", "r2", "r", 221, "cpu"
    A_.plan, A_.output_dir = str(tmp_path / "plan.json"), str(tmp_path / "out")
    return R.run_draw(A_()), calls, tmp_path / "out"


def test_run_draw_reads_v7_after_a_clean_reproduction(monkeypatch, tmp_path):
    status, calls, out = fake_run_draw(monkeypatch, tmp_path)
    assert status == 0 and calls == [([R.BASE], False), ([R.ARM], True)]
    shard = json.loads((out / "run-draw221.json").read_text())
    assert shard["reproduced"] and shard["rows"][0]["forms"][R.ARM]["copied_from"] == R.BASE
    assert shard["rows"][1]["forms"][R.ARM]["copied_from"] is None and shard["rows"][1]["forms"][R.ARM]["frames"] == 60


def test_run_draw_refuses_the_pod_on_an_environment_miss(monkeypatch, tmp_path):
    status, calls, out = fake_run_draw(monkeypatch, tmp_path, env=dict(ENV, torch="2.13.0+cu128"))
    assert status == R.REFUSED and all(f == [R.BASE] for f, _ in calls)                         # no v7 reading
    assert (out / "refused-draw221.json").exists() and not (out / "run-draw221.json").exists()
    rec = json.loads((out / "refused-draw221.json").read_text())
    assert rec["v7_read"] is False and rec["reproduction"]["misses"]


def test_control_refuses_another_plan():
    p = plan_of()
    sh = dict(shard_of(p), plan_sha256="a")
    assert R.control_rows(sh, p, draw=201, plan_sha256="a") == []
    assert any("another plan" in m for m in R.control_rows(sh, p, draw=201, plan_sha256="b"))


def fig(point=0., lower=0., ci_low=0., holds=True):
    one = dict(difference=point, lower_adjusted=lower, ci95=[ci_low, point + .1])
    raw = dict(pooled=dict(difference=0.), left=dict(difference=0.), right=dict(difference=0.))
    return dict(margin=dict(one), specific=dict(one), spotting=dict(one), bleu=dict(one), wrist=dict(raw=raw), wrist_guard=dict(holds=holds))


def test_stage_b_reads_bounds_not_points():
    ok = R.stage_b_checks(fig(), fig())
    assert all(ok.values())
    whole = fig()
    whole["margin"] = dict(difference=0., lower_adjusted=-.02, ci95=[-.02, .02])                   # V20: point passes, bound fails
    assert not R.stage_b_checks(whole, fig())["primary_non_inferior"]
    sub = fig()
    sub["specific"] = dict(difference=0., lower_adjusted=-.06, ci95=[-.06, .06])                    # V17
    assert not R.stage_b_checks(fig(), sub)["changed_specific"]
    sub = fig()
    sub["margin"] = dict(difference=0., lower_adjusted=-.06, ci95=[-.06, .06])
    assert not R.stage_b_checks(fig(), sub)["changed_margin"]
    whole = fig()
    whole["spotting"] = dict(difference=0., lower_adjusted=0., ci95=[-.03, .03])                    # V19: the 2.5th percentile decides
    assert not R.stage_b_checks(whole, fig())["spotting"]
    assert not R.stage_b_checks(fig(holds=False), fig())["wrist_guard"]                           # V18
    assert R.stage_b_checks(fig(lower=-.049), fig(lower=-.049))["changed_margin"]
    assert not R.stage_b_checks(fig(lower=-.016), fig())["primary_non_inferior"]


def test_stage_a_changed_bar_is_005():
    sub = fig()
    sub["margin"] = dict(difference=-.07, lower_adjusted=-.2, ci95=[-.2, 0.])                      # V21
    assert not R.stage_a_checks(fig(), sub)["changed_margin"]
    sub["margin"] = dict(difference=-.049, lower_adjusted=-.2, ci95=[-.2, 0.])
    assert R.stage_a_checks(fig(), sub)["changed_margin"]


def prow(changed=True, s6=1, s7=2, unsigned=0, regressed=False, short=False, floor=True):
    return dict(changed=changed, coverage=dict(content=3, signed6=s6, signed7=s7 if changed else s6, unsigned=unsigned),
                meaning_regressed=regressed, v7=dict(shorter_than_official=short, floor=floor, added=10) if changed else None)


def test_preconditions_each_refuse(monkeypatch):
    rows = [prow() for _ in range(400)]
    nat, ch = list(range(400)), list(range(400))
    assert R.preconditions(rows, nat, ch, "B") == []
    assert R.preconditions(rows, nat, ch[:349], "B")                                              # V22: MIN_CHANGED_B
    assert R.preconditions(rows, nat, ch[:349], "A") == []
    flat = [prow(changed=False) for _ in range(5)]
    assert R.preconditions(flat, list(range(5)), [], "A")                                        # V23: no coverage gain
    assert R.preconditions([prow(unsigned=1)] + rows[1:], nat, ch, "B")                           # V23: a word unsigned
    assert R.preconditions([prow(regressed=True)] + rows[1:], nat, ch, "B")                       # V24
    assert R.preconditions([prow(short=True)] + rows[1:], nat, ch, "B")                           # V25
    assert R.preconditions([prow(floor=False)] + rows[1:], nat, ch, "B")


def test_base_verdict_checks():
    good = dict(declared_rule_sha256=R.WF_RULE_SHA256, void=False, go=True, adopted=True)
    R.check_base_verdict(good, "A")
    R.check_base_verdict(good, "B")
    for bad, st in ((dict(good, declared_rule_sha256="x"), "A"), (dict(good, void=True), "B"), (dict(good, go=False), "A"),
                    (dict(good, adopted=False), "B")):                                          # V26, V36
        with pytest.raises(SystemExit):
            R.check_base_verdict(bad, st)


def test_audited_index_must_come_from_the_built_index_and_the_frozen_fill(monkeypatch):
    R.check_audit_index(dict(audit=dict(base_index_sha256=R.BANK_INDEX_SHA256)))
    with pytest.raises(SystemExit):
        R.check_audit_index(dict(audit=dict(base_index_sha256="other")))                          # V27
    with pytest.raises(SystemExit):
        R.check_audit_index({})
    monkeypatch.setattr(R, "AUDITED_INDEX_SHA256", "a" * 64)
    monkeypatch.setattr(R, "FILL_SHA256", "b" * 64)
    with pytest.raises(SystemExit, match="frozen list"):                                          # V28
        R.load_audited_index(Mem())


def test_bootstrap_count_is_the_rules():
    R.check_bootstrap(R.BOOT)
    with pytest.raises(SystemExit):
        R.check_bootstrap(2000)                                                                   # V33


def test_code_pins_and_avatar(monkeypatch):
    import rc_translate as rc
    for name in ("mpack_code_misses", "lmiss_code_misses", "wfreeze_code_misses"):
        monkeypatch.setattr(rc, name, lambda: [])
    monkeypatch.setattr(rc, "avatar_code_digest", lambda: R.AVATAR_CODE_DIGEST)
    assert R.code_pin_misses() == []
    monkeypatch.setattr(rc, "wfreeze_code_misses", lambda: ["x"])
    assert R.code_pin_misses() == ["v6 pin: x"]
    monkeypatch.setattr(rc, "avatar_code_digest", lambda: "0")
    assert "avatar" in R.code_pin_misses()[-1]


def plan_stubs(monkeypatch, words6=("say",), frames_under_views=50):
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    from signtranslator.generation import dm_bank as B
    rows6 = [dict(tokens=["the"], kind="unmatched", entry=None), dict(tokens=["officer"], kind="unmatched", entry=None),
             dict(tokens=["said"], kind="fallback", entry="say")]
    monkeypatch.setattr(X, "selection", lambda text, res, form: (rows6, list(words6), [None] * len(words6)))
    monkeypatch.setattr(B, "bank_fill", lambda rows, text, table: [rows[0], dict(rows[1], kind="exact", entry="dm:officer", via="dm-bank"), rows[2]])
    monkeypatch.setattr(R, "coverage", lambda *a: dict(content=2, signed6=1, signed7=2, unsigned=0))
    monkeypatch.setattr(R, "meaning_regressed", lambda *a: False)
    monkeypatch.setattr(MPR, "timing_record", lambda text, res, b, t: dict(official=dict(frames=40)))
    monkeypatch.setattr(R, "bank_views", lambda b, res, index: ("b7", "r7"))

    def form_timing(text, words, b, res, official):
        frames = 50 if b != "b7" else (frames_under_views if list(words) == ["say"] else 70)
        return dict(frames=frames, vt_frames=frames, floor=True)
    monkeypatch.setattr(R, "form_timing", form_timing)


def test_sentence_plan_checks_v6_words_and_frames(monkeypatch):
    plan_stubs(monkeypatch)
    out = R.sentence_plan("The officer said.", {}, {}, dict(table={}), None, dict(words=["say"], frames=50))
    assert out["changed"] and out["v7"]["frames"] == 70 and out["v7"]["added"] == 20
    with pytest.raises(SystemExit, match="stored base"):                                          # V34
        R.sentence_plan("The officer said.", {}, {}, dict(table={}), None, dict(words=["go"], frames=50))
    plan_stubs(monkeypatch, frames_under_views=51)
    with pytest.raises(SystemExit, match="bank's views"):                                         # V35
        R.sentence_plan("The officer said.", {}, {}, dict(table={}), None, dict(words=["say"], frames=50))


def test_a_zero_word_form_is_the_blank_as_the_freeze_read_stored_it(monkeypatch):
    """wrist_freeze_read.compose_forms: no word -> stacked_read.blank_of(template, frames), its digest the blank's, no finger filter."""
    import engine as ENG
    import stacked_read as S
    from signtranslator.generation import wrist_composition as WC
    from signtranslator.generation import composition_v2 as CV2
    from tests.test_generation_signing_space import signer_state
    template = signer_state(3, frames=10, amplitude=.6)

    def boom(*a, **k):
        raise AssertionError("a zero-word form is not composed")
    monkeypatch.setattr(ENG, "compose_variant", boom)
    monkeypatch.setattr(CV2, "finger_filter_state", boom)
    d, st = R.compose({}, {}, {}, [], 57, sid="x", hz=5., order=4, margin=.1, template=template)
    want = S.blank_of(template, 57)
    assert len(st.timestamps) == 57 and d == WC.state_digest(want) == WC.state_digest(st)
    src = (ROOT / "scripts" / "wrist_freeze_read.py").read_text()
    assert "S.blank_of(template, x[\"frames\"])" in src and "if filtered and x[\"words\"]:" in src    # the base's own rule, unchanged


def test_bank_states_load_each_medoid_at_its_pin(tmp_path):
    from tests.test_generation_signing_space import signer_state
    from signtranslator.generation import dm_bank as B
    st = signer_state(5, frames=12, amplitude=.6)
    sha = st.save(tmp_path / "e.npz")
    key = "acquisition/2026-12-29-v1/dm-news-bank-v1/s3/exemplars/abc-00.npz"
    inst = dict(state_key=key, state_sha256=sha, seconds=.5, fraction=[.1, .9], core_seconds=.4)
    index = dict(entries={"dm:officer": dict(B.bank_entry("officer", [dict(inst, episode="e")]))})
    out = R.bank_states(Mem({key: (tmp_path / "e.npz").read_bytes()}), index, ["dm:officer"])
    assert set(out) == {"dm:officer"} and len(out["dm:officer"].timestamps) == 12
    with pytest.raises(Exception):
        R.bank_states(Mem({key: b"other bytes"}), index, ["dm:officer"])


def lost_frames(state, channel="body", joint=2, frames=slice(3, 6), never=None):
    """``state`` with ``joint`` untracked on ``frames`` (and ``never`` untracked on every frame), as a monocular clip loses joints."""
    from dataclasses import replace
    c = state.channels[channel]
    valid = c.valid.copy()
    valid[frames, joint] = False
    if never is not None:
        valid[:, never] = False
    return replace(state, channels=dict(state.channels, **{channel: replace(
        c, values=np.where(valid[..., None], c.values, 0.), valid=valid, observed=c.observed & valid,
        confidence=np.where(valid, c.confidence, 0.))}))


def test_hold_fill_holds_lost_frames_and_leaves_never_tracked_joints_absent():
    from dataclasses import replace
    import rc_dm_bank as RDB
    from tests.test_generation_signing_space import signer_state
    ex = signer_state(2, frames=12, amplitude=.6)
    ex = replace(lost_frames(ex, never=5), timestamps=np.asarray(ex.timestamps) + 165.)
    st = RDB.hold_fill(ex)
    c = st.channels["body"]
    assert float(st.timestamps[0]) == 0.
    assert c.valid[:, 2].all() and not c.observed[3:6, 2].any() and RDB.HOLD_FILL in c.inference_method       # held, not observed
    assert np.allclose(c.values[3, 2], c.values[2, 2]) and np.allclose(c.values[5, 2], c.values[6, 2])   # nearest tracked frame
    assert not c.valid[:, 5].any() and np.all(c.values[:, 5] == 0) and not c.observed[:, 5].any()          # D3: never tracked: absent
    assert np.allclose(c.values[:3, 2], ex.channels["body"].values[:3, 2])
    untouched = RDB.hold_fill(signer_state(3, frames=8, amplitude=.6))
    assert all(untouched.channels[n].inference_method == signer_state(3, frames=8, amplitude=.6).channels[n].inference_method
               for n in untouched.channels)


def generator_shaped(state):
    """The test factory's state with each channel's element count the generator's (an absent channel where they differ)."""
    from dataclasses import replace
    import rc_dm_bank as RDB
    channels = {}
    for n, c in state.channels.items():
        k = len(RDB.GENERATOR_LAYOUT[n][0])
        if c.values.shape[1] == k:
            channels[n] = c
        else:
            T, w = c.values.shape[0], c.values.shape[2]
            channels[n] = replace(c, values=np.zeros((T, k, w)), valid=np.zeros((T, k), bool), observed=np.zeros((T, k), bool),
                                  confidence=np.zeros((T, k)), labels=tuple(f"x{j}" for j in range(k)), inference_method=None)
    return replace(state, channels=channels)


def test_exemplars_conform_to_the_fixed_generator_layout(monkeypatch):
    import rc_dm_bank as RDB
    from signtranslator.data import layout_adapter as LA
    from tests.test_generation_signing_space import signer_state
    ex = generator_shaped(signer_state(2, frames=12, amplitude=.6))
    assert RDB.layout_misses(ex)                                                  # the test factory's layout is not the generator's
    tpl = RDB.layout_template(ex)
    assert RDB.layout_misses(tpl) == []
    seen = []
    monkeypatch.setattr(LA, "conform", lambda st, template: seen.append(RDB.layout_misses(template)) or st)
    out = RDB.conform_exemplars({"dm:x": ex})
    assert seen == [[]] and float(out["dm:x"].timestamps[0]) == 0.               # conformed to the pinned layout, then hold-filled
    assert RDB.GENERATOR_LAYOUT["body"][2:] == ("unitless", "sapiens-two-view-swing-ik-y-up-v1")
    assert RDB.GENERATOR_LAYOUT["root_translation"][0] == ("torso_anchor",)


def test_the_v7_draw_conforms_its_exemplars():
    src = (ROOT / "scripts" / "dm_v7_read.py").read_text()
    run = src[src.index("def run_draw"):src.index("def run_preflight")]
    assert "bank_exemplars(store, index, plan[\"rows\"], changed, states)" in run and "conform_exemplars" in src
    rc = (ROOT / "scripts" / "rc_translate.py").read_text()
    assert "DMB.conform_exemplars(st_dm)" in rc                                   # the same fixed template as the read



# ---- second re-review (W4, W6, W9, W10) ---------------------------------------------------------------------------------------------

def test_declared_gate_requires_the_declared_line_even_when_the_hash_check_passes(monkeypatch, tmp_path):
    rule, sha = declared_rule(tmp_path, line=False)
    monkeypatch.setattr(R, "RULE", rule)
    monkeypatch.setattr(R, "check_declared", lambda s: s)                       # W4: a hash check that passes on the PENDING rule
    with pytest.raises(SystemExit, match="Declared"):
        R.declared_gate(sha)
    rule2, sha2 = declared_rule(tmp_path / "ok" if (tmp_path / "ok").mkdir() is None else tmp_path)
    monkeypatch.setattr(R, "RULE", rule2)
    assert R.declared_gate(sha2) == sha2


def test_make_plan_refuses_when_rc0_pins_fail(monkeypatch):
    monkeypatch.setattr(R, "code_pin_misses", lambda: ["v6 pin: rc_translate.py"])
    stage("A")
    with pytest.raises(SystemExit, match="pins"):                                 # W6: refused before anything is opened
        R.make_plan(None)


def test_run_draw_refuses_a_plan_under_another_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "declared_gate", lambda sha: "declared")
    monkeypatch.setattr(R, "code_pin_misses", lambda: [])
    monkeypatch.setattr(R, "open_store", lambda spec, st: stage(st) or Mem())
    (tmp_path / "plan.json").write_text(json.dumps(dict(stage="A", draws=[221], rule_sha256="other")))

    class A_:
        stage, store, declared_sha, draw, device = "A", "r2", "declared", 221, "cpu"
        plan, output_dir = str(tmp_path / "plan.json"), str(tmp_path / "out")
    with pytest.raises(SystemExit, match="declared plan"):                         # W9
        R.run_draw(A_())


def preflight(monkeypatch, tmp_path, plan, env=ENV):
    monkeypatch.setattr(R, "declared_gate", lambda sha: "declared")
    monkeypatch.setattr(R, "code_pin_misses", lambda: [])
    monkeypatch.setattr(R, "open_store", lambda spec, st: stage(st) or Mem())
    monkeypatch.setattr(R, "environment", lambda: dict(env))
    monkeypatch.setattr(R, "stored_draw", lambda store, k: (dict(environment=dict(ENV)), {}))
    (tmp_path / "plan.json").write_text(json.dumps(plan))

    class A_:
        stage, store, declared_sha, draws = "A", "r2", "declared", [221, 222]
    A_.plan = str(tmp_path / "plan.json")
    return R.run_preflight(A_())


def test_preflight_needs_the_plan_made_by_this_code_under_the_declared_rule(monkeypatch, tmp_path):
    good = dict(rule_sha256="declared", code_digest="c", stage="A")
    assert preflight(monkeypatch, tmp_path, good) == 0
    assert preflight(monkeypatch, tmp_path, dict(good, rule_sha256="other")) == R.REFUSED            # W10
    assert preflight(monkeypatch, tmp_path, dict(good, code_digest="other")) == R.REFUSED
    assert preflight(monkeypatch, tmp_path, dict(good, stage="B")) == R.REFUSED
    assert preflight(monkeypatch, tmp_path, good, env=dict(ENV, gpu="NVIDIA A40")) == R.REFUSED


def test_the_read_refuses_a_generator_state_off_the_pinned_layout(monkeypatch):
    import rc_dm_bank as RDB
    from tests.test_generation_signing_space import signer_state
    monkeypatch.setattr(R, "bank_states", lambda store, index, entries: {})
    off = signer_state(1, frames=6, amplitude=.6)
    with pytest.raises(SystemExit, match="pinned layout"):
        R.bank_exemplars(Mem(), {}, [], [], {"w": off})
    on = RDB.layout_template(generator_shaped(off))
    assert R.bank_exemplars(Mem(), {}, [], [], {"w": on}) == {}
