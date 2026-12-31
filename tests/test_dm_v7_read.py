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
                 v7={str(draw): dict(frames=60)} if i in changed else None) for i in range(n)]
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
