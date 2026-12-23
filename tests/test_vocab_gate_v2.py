"""The vocabulary gate v2 job (scripts/vocab_gate_v2.py, runpod/fleet/vocab_gate_v2.sh; DRAFT rule reports/vocab_gate_v2_rule.md): v1's
prefix is never written, only the stated entries are measured or judged, every output is write-once, the thresholds and the G1 code are
v1's own objects, and the union only extends v1. No R2, no GPU."""
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vocab_gate as G  # noqa: E402
import vocab_gate_v2 as V  # noqa: E402

JOB = ROOT / "runpod/fleet/vocab_gate_v2.sh"
SOURCE = (ROOT / "scripts/vocab_gate_v2.py").read_text()
O = G.O


def store_at(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    return DirectoryStore(tmp_path / "s")


def gate_rule():
    from signtranslator.generation.vocabulary_expansion import GATE
    return dict(GATE)


def v1_fixture(**kw):
    """A v1 gate: G1 records for the five left-out modal entries and a few others; v1's own hashes."""
    targets = {e: dict(source="stored", r5=.9, passes=True) for e in V.V1_MEASURED + ("that", "there")}
    targets["we"] = dict(source="stored", r5=.1, passes=False)
    fix = sorted(e for e, t in targets.items() if t["passes"])
    admitted = {"different": 1.2}
    out = dict(kind=G.PROBE, void=False, smoke=False, rule=gate_rule(), targets=targets, fix_targets=fix,
               fix_targets_sha256=G.canonical_sha256(fix), admitted=admitted, admitted_sha256=G.canonical_sha256(admitted))
    out.update(kw)
    return out


def row(entry, *, label="MUST", ranks=(1,) * 16, samples=16):
    return dict(part="targets", entry=entry, label=label, ranks=list(ranks), v2_ranks=list(ranks), chosen=0, agreement=1.,
                samples=samples, seeds=[], seconds=1.)


def lists_fixture(entries=("must", "can"), smoke=False):
    return dict(kind=f"{V.PROBE}-lists", smoke=smoke, draw=G.GATE_DRAW, stated=list(V.ENTRIES),
                lists=dict(candidates={}, incumbents={}, targets={e: 1. for e in entries}, letters={}), stored_r5={},
                extends=dict(key=V.V1_GATE[0], sha256=V.V1_GATE[1]), inputs={}, counts=dict(targets=len(entries)))


def shard(rows, samples=16, **kw):
    return dict(dict(shard=0, shards=1, rows=rows, lists_sha256="L", code_digest="C", environment=dict(gpu="g"), samples=samples,
                     draw=G.GATE_DRAW, recipe=G.RECIPE), **kw)


def v2_fixture(passing=("must",), entries=("must", "can"), **kw):
    targets = {e: dict(source="gate", r5=.9 if e in passing else .1, label=e.upper(), passes=e in passing) for e in entries}
    fix = sorted(passing)
    out = dict(kind=V.PROBE, void=False, smoke=False, rule=gate_rule(), extends=dict(key=V.V1_GATE[0], sha256=V.V1_GATE[1]),
               entries=sorted(entries), targets=targets, fix_targets=fix, fix_targets_sha256=G.canonical_sha256(fix), admitted={},
               admitted_sha256=G.canonical_sha256({}))
    out.update(kw)
    return out


# ---- v1 untouched ---------------------------------------------------------------------------------------------------------------

def test_v2_never_writes_v1s_prefix_and_reads_nothing_else_under_round20(tmp_path):
    inner = store_at(tmp_path)
    allowed = [V.V1_GATE[0], f"{G.PREFIX}/void/x.json", f"{O}/round20/comp-a5/draw5-cache/attempt1/index.json", f"{V.PREFIX}/gate.json",
               G.R10[0], G.V2_RUN[0], G.W14B[0]]
    denied = [f"{O}/round20/stacked-read/inputs/fresh-set.json", f"{O}/round20/stacked-read/verdict.json", f"{O}/round20/reserve.json",
              f"{O}/round20/d20.json", f"{G.PREFIX}/runs/20261221T152825Z/shards/run-shard-0.json", f"{O}/round20/c20.json",
              f"{O}/round20/comp-a5/draw1-cache/attempt1/shard-0-of-4.json", "training-runs/back-translator-kp2d/best.json",
              "training-runs/state-back-translator-v2/best.json", f"{O}/round20/vocab-gate-v3/gate.json"]
    for key in allowed + denied:
        inner.put(key, b"{}")
    store = V.Store(inner)
    for key in allowed:
        assert store.get(key) == b"{}"
    for key in denied:
        with pytest.raises(SystemExit, match="reads no sentence-level read"):
            store.get(key)
    for key in (V.V1_GATE[0], f"{G.PREFIX}/runs/x/gate.json", f"{G.PREFIX}/void/x.json", f"{O}/round20/vocab-gate-v2x/a.json"):
        with pytest.raises(SystemExit, match="writes under"):
            store.put(key, b"x")
    store.put(f"{V.PREFIX}/logs/x.log", b"x")
    assert V.PREFIX != G.PREFIX and not V.PREFIX.startswith(G.PREFIX + "/") and V.GATE_KEY != G.GATE_KEY


def test_uploads_go_under_v2_only_and_leave_v1_byte_identical(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    inner.put(V.V1_GATE[0], b'{"v1": 1}')
    monkeypatch.setattr(V, "open_store", lambda spec: V.Store(inner))
    out = tmp_path / "out"
    (out / "inputs").mkdir(parents=True)
    (out / "inputs/lists.json").write_text("{}")
    (out / "gate.json").write_text("{}")
    with pytest.raises(SystemExit, match="v2 uploads under"):
        V.run_upload(types.SimpleNamespace(store="x", out_dir=str(out), prefix=G.PREFIX, partial=False))
    with pytest.raises(SystemExit, match="v2 uploads under"):
        V.run_upload(types.SimpleNamespace(store="x", out_dir=str(out), prefix=f"{O}/round20/vocab-gate-v2-other", partial=False))
    assert V.run_upload(types.SimpleNamespace(store="x", out_dir=str(out), prefix=V.PREFIX, partial=False)) == 0
    assert inner.get(V.V1_GATE[0]) == b'{"v1": 1}' and sorted(inner.list(G.PREFIX + "/")) == [V.V1_GATE[0]]
    assert sorted(inner.list(V.PREFIX + "/")) == [f"{V.PREFIX}/gate.json", f"{V.PREFIX}/inputs/lists.json"]


def test_the_v1_code_is_not_edited_by_v2():
    assert "G.PREFIX}/void/" in SOURCE and SOURCE.count("make_store(") == 1
    import re
    for word in ("G.GATE_DRAW =", "G.RECIPE =", "G.target_g1 =", "G.PREFIX =", "setattr(G", "GATE.update"):
        assert word not in SOURCE, word
    code = SOURCE.replace('``GATE["v3d_r5"]``', "")
    assert not re.search(r"(?<![\w.])GATE\s*=(?!=)", code) and not re.search(r"(?<![\w.])GATE\[", code)   # no GATE of its own, no edit
    assert G.PREFIX == f"{O}/round20/vocab-gate" and G.GATE_KEY == f"{G.PREFIX}/gate.json"


def test_v1_must_be_the_pinned_non_void_gate_under_gate(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    store = V.Store(inner)
    monkeypatch.setattr(G, "pinned", lambda s, pin: s.get(pin[0]))
    inner.put(V.V1_GATE[0], json.dumps(v1_fixture()).encode())
    assert V.v1_gate(store)["kind"] == G.PROBE
    for bad in (dict(void=True), dict(smoke=True), dict(kind="other"), dict(rule=dict(gate_rule(), v3d_r5=.4))):
        (tmp_path / "s" / V.V1_GATE[0]).write_text(json.dumps(v1_fixture(**bad)))
        with pytest.raises(SystemExit):
            V.v1_gate(store)
    (tmp_path / "s" / V.V1_GATE[0]).write_text(json.dumps(v1_fixture()))
    inner.put(f"{G.PREFIX}/void/gate-x.json", b"{}")
    with pytest.raises(SystemExit, match="void marker"):
        V.v1_gate(store)


# ---- list restriction -----------------------------------------------------------------------------------------------------------

def test_the_stated_list_and_entries_subsets():
    assert V.ENTRIES == ("must", "can")
    assert set(V.V1_MEASURED) == {"cannot", "future", "maybe", "should", "not"} and not set(V.V1_MEASURED) & set(V.ENTRIES)
    assert V.parse_entries(None) == ("must", "can") and V.parse_entries("can, MUST") == ("must", "can") and V.parse_entries("must") == ("must",)
    for bad in ("must,will", "cannot", "need", "", ",", "must,must"):
        with pytest.raises(SystemExit, match="only a subset"):
            V.parse_entries(bad)


def test_select_entries_refuses_anything_v1_measured_or_outside_r10():
    r10 = {e: 1. for e in ("must", "can", "that") + V.V1_MEASURED}
    v1 = v1_fixture()
    assert V.select_entries(("must", "can"), r10=r10, labels=["MUST"], v1=v1, stored={}) == {"must": 1., "can": 1.}
    with pytest.raises(SystemExit, match="only a subset"):
        V.select_entries(("must", "that"), r10=r10, labels=[], v1=v1, stored={})
    with pytest.raises(SystemExit, match="re-judges"):
        V.select_entries(("must",), r10=r10, labels=[], v1=v1_fixture(targets=dict(v1["targets"], must={})), stored={})
    with pytest.raises(SystemExit, match="re-judges"):
        V.select_entries(("can",), r10=r10, labels=[], v1=v1, stored={"can": .7})
    with pytest.raises(SystemExit, match="not an official r10 entry"):
        V.select_entries(("can",), r10={k: v for k, v in r10.items() if k != "can"}, labels=[], v1=v1, stored={})
    short = {k: t for k, t in v1["targets"].items() if k != "maybe"}         # a left-out entry without a v1 record: the premise fails
    with pytest.raises(SystemExit, match="amending"):
        V.select_entries(("must",), r10=r10, labels=[], v1=v1_fixture(targets=short), stored={})


def test_lists_run_and_verdict_refuse_entries_outside_the_stated_list(tmp_path):
    V.check_lists(lists_fixture())
    bad = lists_fixture(("must", "will"))
    with pytest.raises(SystemExit, match="outside the stated list"):
        V.check_lists(bad)
    with pytest.raises(SystemExit, match="targets only"):
        V.check_lists(dict(lists_fixture(), lists=dict(lists_fixture()["lists"], candidates={"x": 1.})))
    with pytest.raises(SystemExit, match="targets only"):
        V.check_lists(lists_fixture(()))
    with pytest.raises(SystemExit, match="stored R5"):
        V.check_lists(dict(lists_fixture(), stored_r5={"must": .9}))
    with pytest.raises(SystemExit, match="not a v2 lists file"):
        V.check_lists(dict(lists_fixture(), kind="vocab-gate-lists"))
    p = tmp_path / "lists.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="outside the stated list"):
        V.run_run(types.SimpleNamespace(lists=str(p), samples=16, device="cpu", output_file=str(tmp_path / "o.json"), store="x"))
    with pytest.raises(SystemExit, match="outside the stated list"):
        V.gate_v2_verdict(bad, {}, v1_fixture(), [shard([])])


def test_run_calls_v1s_own_run_with_the_lists_sample_count(tmp_path, monkeypatch):
    p = tmp_path / "lists.json"
    p.write_text(json.dumps(lists_fixture()))
    seen = []
    monkeypatch.setattr(G, "main", lambda argv: seen.append(argv) or 0)
    args = types.SimpleNamespace(lists=str(p), samples=16, device="cuda", output_file="o.json", store="r2")
    assert V.run_run(args) == 0
    assert seen == [["run", "--lists", str(p), "--shard", "0", "--shards", "1", "--samples", "16", "--device", "cuda", "--output-file",
                     "o.json", "--store", "r2"]]
    with pytest.raises(SystemExit, match="needs 16"):
        V.run_run(types.SimpleNamespace(**dict(vars(args), samples=4)))
    assert V.run_run(types.SimpleNamespace(**dict(vars(args), samples=None))) == 0 and seen[-1][8] == "16"      # default: the rule's 16
    p.write_text(json.dumps(lists_fixture(smoke=True)))
    with pytest.raises(SystemExit, match="needs 4"):
        V.run_run(args)
    assert V.run_run(types.SimpleNamespace(**dict(vars(args), samples=None))) == 0 and seen[-1][8] == str(G.SMOKE_SAMPLES)


# ---- same thresholds and G1 code as v1 ------------------------------------------------------------------------------------------

def test_the_thresholds_and_g1_are_v1s_objects_not_copies():
    from signtranslator.generation import vocabulary_expansion as X
    assert V.rule() == X.GATE and V.rule() is not X.GATE
    assert V.G is G and V.G.target_g1 is G.target_g1 and V.G.RECIPE is G.RECIPE and V.G.GATE_DRAW == 200
    assert "from signtranslator.generation.vocabulary_expansion import GATE" in SOURCE
    assert "G.target_g1(" in SOURCE and 'G.main(["run"' in SOURCE
    for literal in ("0.5", ".5,", "v3d_r5=", "top=", "= 16", "=16", "0.10", "0.90", "def target_g1", "def r5"):
        assert literal not in SOURCE, literal


def test_the_verdict_is_v1s_target_g1_under_gate():
    lists = lists_fixture()
    rows = [row("must", ranks=[1] * 8 + [50] * 8), row("can", label=None)]
    merged = G.merge_shards([shard(rows)], lists)
    gate = V.gate_v2_verdict(lists, merged, v1_fixture(), [shard(rows)])
    assert gate["rule"] == gate_rule() and gate["entries"] == ["can", "must"]
    assert gate["targets"]["must"] == G.target_g1("must", {}, rows[0], gate_rule()) and gate["targets"]["must"]["passes"] is True
    assert gate["targets"]["can"]["passes"] is False                     # an unlabelled target fails G1, as in v1
    assert gate["fix_targets"] == ["must"] and gate["fix_targets_sha256"] == G.canonical_sha256(["must"])
    assert gate["admitted"] == {} and gate["extends"] == dict(key=V.V1_GATE[0], sha256=V.V1_GATE[1]) and not gate["void"]
    rows[0] = row("must", ranks=[1] * 7 + [50] * 9)                       # R5 7/16 < 0.5
    gate = V.gate_v2_verdict(lists, G.merge_shards([shard(rows)], lists), v1_fixture(), [shard(rows)])
    assert gate["fix_targets"] == []
    with pytest.raises(SystemExit, match="another rule|not vocabulary_expansion.GATE"):
        V.gate_v2_verdict(lists, merged, v1_fixture(rule=dict(gate_rule(), v3d_r5=.25)), [shard(rows)])
    for bad in (dict(samples=4), dict(draw=201), dict(recipe=dict(G.RECIPE, guidance=2.))):
        with pytest.raises(SystemExit, match="v1's recipe"):
            V.gate_v2_verdict(lists, merged, v1_fixture(), [shard(rows, **bad)])


def test_a_smoke_is_judged_on_four_samples_and_passes_nothing():
    lists = lists_fixture(smoke=True)
    rows = [row("must", ranks=[1] * 4, samples=4), row("can", label=None, ranks=[1] * 4, samples=4)]
    gate = V.gate_v2_verdict(lists, G.merge_shards([shard(rows, samples=4)], lists), v1_fixture(), [shard(rows, samples=4)])
    assert gate["smoke"] is True and gate["fix_targets"] == []


# ---- write-once ------------------------------------------------------------------------------------------------------------------

def test_preflight_refuses_a_standing_v2_gate_a_void_or_a_stray_key(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    monkeypatch.setattr(V, "open_store", lambda spec: V.Store(inner))
    monkeypatch.setattr(V, "code_digest", lambda: "d" * 64)
    monkeypatch.setattr(G, "pinned", lambda s, pin: s.get(pin[0]))
    inner.put(V.V1_GATE[0], json.dumps(v1_fixture()).encode())
    inner.put(f"{V.PREFIX}/smoke/x/gate.json", b"{}")
    inner.put(f"{V.PREFIX}/runs/x/inputs/lists.json", b"{}")
    args = types.SimpleNamespace(store="x")
    assert V.run_preflight(args) == 0
    inner.put(V.GATE_KEY, b"{}")
    with pytest.raises(SystemExit, match="write-once"):
        V.run_preflight(args)
    (tmp_path / "s" / V.GATE_KEY).unlink()
    inner.put(f"{V.PREFIX}/void/x.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        V.run_preflight(args)
    (tmp_path / "s" / V.PREFIX / "void/x.json").unlink()
    inner.put(f"{V.PREFIX}/shards/run-shard-0.json", b"{}")
    with pytest.raises(SystemExit, match="outside"):
        V.run_preflight(args)


def test_uploads_and_outputs_are_write_once(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    monkeypatch.setattr(V, "open_store", lambda spec: V.Store(inner))
    out = tmp_path / "out"
    out.mkdir()
    (out / "gate.json").write_text('{"a": 1}')
    inner.put(V.GATE_KEY, b'{"stored": 1}')
    with pytest.raises(SystemExit, match="write-once"):                 # even a byte-identical file is not re-uploaded over a stored key
        V.run_upload(types.SimpleNamespace(store="x", out_dir=str(out), prefix=V.PREFIX, partial=False))
    assert inner.get(V.GATE_KEY) == b'{"stored": 1}'
    assert V.run_upload(types.SimpleNamespace(store="x", out_dir=str(out), prefix=V.PREFIX, partial=True)) == 0     # partial: skipped
    assert inner.get(V.GATE_KEY) == b'{"stored": 1}'
    log = tmp_path / "l.log"
    log.write_text("x")
    V.run_upload_log(types.SimpleNamespace(store="x", file=str(log), key=f"{V.PREFIX}/logs/a.log"))
    with pytest.raises(SystemExit, match="write-once"):
        V.run_upload_log(types.SimpleNamespace(store="x", file=str(log), key=f"{V.PREFIX}/logs/a.log"))
    from tok_probes import write_report_once
    write_report_once(tmp_path / "g.json", {})
    with pytest.raises(SystemExit, match="write-once"):
        write_report_once(tmp_path / "g.json", {})


# ---- the union ---------------------------------------------------------------------------------------------------------------------

def test_the_union_only_extends_v1():
    v1, v2 = v1_fixture(), v2_fixture()
    u = V.union_gates(v1, v2)
    assert u["fix_targets"] == sorted(set(v1["fix_targets"]) | {"must"}) and set(v1["fix_targets"]) <= set(u["fix_targets"])
    assert u["fix_targets_sha256"] == G.canonical_sha256(u["fix_targets"])
    assert u["admitted"] == v1["admitted"] and u["admitted_sha256"] == v1["admitted_sha256"]
    assert "we" not in u["fix_targets"] and "can" not in u["fix_targets"]
    none = V.union_gates(v1, v2_fixture(passing=()))                    # v2 passes nothing: exactly v1
    assert none["fix_targets"] == v1["fix_targets"] and none["fix_targets_sha256"] == v1["fix_targets_sha256"]


@pytest.mark.parametrize("v1kw,v2kw,match", [
    ({}, dict(void=True), "non-void"),
    ({}, dict(smoke=True), "non-void"),
    (dict(void=True), {}, "non-void"),
    ({}, dict(extends=dict(key=V.V1_GATE[0], sha256="0" * 64)), "another gate"),
    ({}, dict(admitted={"x": 1.}, admitted_sha256=G.canonical_sha256({"x": 1.})), "admits no entry"),
    ({}, dict(rule=dict(gate_rule(), v3d_r5=.25)), "another rule"),
    ({}, dict(fix_targets_sha256="0" * 64), "own hash"),
    ({}, dict(fix_targets=["can"], fix_targets_sha256=G.canonical_sha256(["can"])), "passing targets"),
])
def test_the_union_refuses(v1kw, v2kw, match):
    with pytest.raises(SystemExit, match=match):
        V.union_gates(v1_fixture(**v1kw), v2_fixture(**v2kw))


def test_the_union_refuses_a_v2_that_re_judges_v1_or_leaves_the_list():
    v2 = v2_fixture(passing=("must", "should"), entries=("must", "should"))
    with pytest.raises(SystemExit, match="outside v2's stated list"):
        V.union_gates(v1_fixture(), v2)
    v1 = v1_fixture(targets=dict(v1_fixture()["targets"], must=dict(source="stored", r5=.1, passes=False)))
    with pytest.raises(SystemExit, match="re-judges"):                  # a v1 failure is never overturned by v2
        V.union_gates(v1, v2_fixture())


def test_the_stored_union_pins_both_gates(tmp_path, monkeypatch):
    import hashlib
    inner = store_at(tmp_path)
    raw1, raw2 = json.dumps(v1_fixture()).encode(), json.dumps(v2_fixture()).encode()
    inner.put(V.V1_GATE[0], raw1)
    inner.put(V.GATE_KEY, raw2)
    monkeypatch.setattr(V, "V1_GATE", (V.V1_GATE[0], hashlib.sha256(raw1).hexdigest()))
    with pytest.raises(SystemExit, match="another gate"):               # the v2 fixture extends the real v1 SHA, not this one
        V.stored_union(V.Store(inner), hashlib.sha256(raw2).hexdigest())
    raw2 = json.dumps(v2_fixture(extends=dict(key=V.V1_GATE[0], sha256=hashlib.sha256(raw1).hexdigest()))).encode()
    (tmp_path / "s" / V.GATE_KEY).write_bytes(raw2)
    with pytest.raises(SystemExit, match="SHA-256"):
        V.stored_union(V.Store(inner), "0" * 64)
    u = V.stored_union(V.Store(inner), hashlib.sha256(raw2).hexdigest())
    assert u["sources"] == [dict(key=V.V1_GATE[0], sha256=hashlib.sha256(raw1).hexdigest()), dict(key=V.GATE_KEY, sha256=hashlib.sha256(raw2).hexdigest())]
    inner.put(f"{V.PREFIX}/void/x.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        V.stored_union(V.Store(inner), hashlib.sha256(raw2).hexdigest())


# ---- the job -----------------------------------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_guards():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ("D=$O/round20/vocab-gate-v2\n", "G=scripts/vocab_gate_v2.py", "EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}", 'measure "$OUT/smoke" 4 --smoke',
                   "run preflight ||", 'measure "$OUT/full" 16', '--prefix "$D/runs/$RUN"', '--prefix "$D/partial/$RUN"', "BUDGET_SECONDS=${BUDGET_SECONDS:-3600}",
                   "VOCAB-GATE-V2-DONE"):
        assert needle in job, needle
    assert "round20/vocab-gate/" not in job.replace("v1's round20/vocab-gate/", "") and "scripts/vocab_gate.py " not in job
    assert job.index('measure "$OUT/smoke"') < job.index("run preflight") < job.index('measure "$OUT/full" 16')
    assert job.index('--prefix "$D/runs/$RUN"') < job.index('upload --out-dir "$OUT/gate" --prefix "$D"')          # gate.json last
    assert "--partial" not in job.split("finish() {")[1].split("}")[0].replace('upload --partial --out-dir "$OUT"', "")


def test_the_rule_file_states_the_entries_and_the_thresholds_source():
    rule = (ROOT / V.RULE_FILE).read_text()
    assert rule.startswith("# Vocabulary gate v2") and "DRAFT" in rule.split("\n\n")[1]
    for needle in ("`must`", "`can`", "`cannot`, `future`, `maybe`, `should`, `not`", "vocabulary_expansion.GATE", "vocab_gate.target_g1",
                   "round20/vocab-gate-v2/", "cbbde609", "No v1 entry is removed", "union_gates"):
        assert needle in rule, needle
