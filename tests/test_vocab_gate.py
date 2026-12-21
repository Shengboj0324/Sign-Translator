"""The vocabulary gate job (scripts/vocab_gate.py, runpod/fleet/vocab_gate.sh): it opens no composed read and no back-translator, its lists, the
gate's decisions from merged measurements (G0-G4, the free-fix targets' G1, the letter check, void), the expansion options a stored gate gives,
the shard merge, the upload order, the sample features on synthetic states, mutants of the gating code, and the job's guards. No R2, no GPU."""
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
import vocab_gate as G  # noqa: E402

JOB = ROOT / "runpod/fleet/vocab_gate.sh"
SOURCE = (ROOT / "scripts/vocab_gate.py").read_text()
O = G.O


def store_at(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    return DirectoryStore(tmp_path / "s")


# ---- no sentence-level read, no back-translator ------------------------------------------------------------------------------------

def test_the_guarded_store_opens_no_composed_read_and_no_back_translator(tmp_path):
    inner = store_at(tmp_path)
    allowed = [G.D20[0], f"{O}/round20/comp-a5/draw3-cache/attempt1/index.json", f"{O}/round20/vocab-gate/gate.json",
               f"{O}/round20/stacked-read/inputs/fresh-set.json", G.R10[0], "training-runs/sign-recognizer-v2/run.json", G.W14B[0]]
    denied = [f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json", f"{O}/round20/w5-variants/draw9-attempt1-official-r10.json",
              f"{O}/round20/w5-variants/w5-verdict.json", f"{O}/round20/w2b-fingers/verdict.json", f"{O}/round20/comp-a5/draw1-attempt1-top10.json",
              f"{O}/round20/comp-a5/draw1-cache/attempt1/shard-0-of-4.json", f"{O}/round20/c20.json", f"{O}/round20/stacked-read/draws/draw201/x.json",
              "training-runs/back-translator-kp2d-uwb-ft-v1/best.json", "training-runs/back-translator-kp2d/checkpoints/step-1.pt",
              "training-runs/state-back-translator-v2/best.json"]
    for key in allowed + denied:
        inner.put(key, b"{}")
    store = G.GuardedStore(inner)
    for key in allowed:
        assert store.get(key) == b"{}" and store.exists(key)
    for key in denied:
        with pytest.raises(SystemExit, match="no sentence-level read"):
            store.get(key)
        with pytest.raises(SystemExit):
            store.exists(key)
    with pytest.raises(SystemExit):                                       # listing a folder of composed reads refuses too
        store.list(f"{O}/round20/comp-a5/")
    assert store.list(f"{O}/round20/vocab-gate/") == [f"{O}/round20/vocab-gate/gate.json"]
    with pytest.raises(SystemExit, match="writes under"):
        store.put(f"{O}/round20/w5-variants/x.json", b"{}")
    store.put(f"{G.PREFIX}/logs/x.log", b"x")


def test_the_gate_code_names_no_back_translator_and_no_composed_read():
    for word in ("load_translator", "reference_log_likelihood", "load_instrument", "TRANSLATOR_RUN", "back-translator-kp2d", "round15_compose_eval.main",
                 "phase-a/", "w5-variants", "w2b-fingers", "-shard0.json", "c20.json"):
        assert word not in SOURCE.replace('"training-runs/back-translator-kp2d-uwb-ft-v1', ""), word
    assert "def open_store" in SOURCE and "GuardedStore(make_store(spec))" in SOURCE
    assert SOURCE.count("make_store(") == 1                      # every store the gate opens is guarded


def test_constants_are_the_reports():
    from signtranslator.generation.vocabulary_expansion import GATE, LETTER_CHECK
    assert GATE == dict(samples=16, top=5, v3d_r5=.5, chosen_rank=5, v2_quantile=.10, agreement_quantile=.90)
    assert LETTER_CHECK["real_accuracy"] == .5 and LETTER_CHECK["letters_needed"] == 20
    assert G.GATE_DRAW == 200 and G.INCUMBENTS == 200 and G.CANDIDATES_EXPECTED == 706
    assert G.LETTER_PARTITIONS == {"train": "train", "val": "heldout"}          # never test
    import stacked_read as S
    import w5_variant_verdict as V
    assert G.GATE_DRAW not in S.DRAWS and G.GATE_DRAW not in V.DRAWS and G.GATE_DRAW != S.SMOKE_DRAW
    assert G.W14B == (V.W14B, V.W14B_SHA) and G.R14B[1] == V.R14B_SHA and G.R10[0] == V.R10


# ---- lists --------------------------------------------------------------------------------------------------------------------------

def test_reachable_targets_and_incumbents_on_a_tiny_vocabulary():
    r10 = {w: 1. for w in ("not", "can", "do", "five", "twenty", "mother", "go", "that", "is", "house", "we")}
    texts = ["I can't go to my mother's house.", "That's 25 dogs.", "We don't do it, she won't."]
    assert G.reachable_targets(texts, r10) == ["can", "five", "mother", "not", "that", "twenty"]          # "do" is a stop word
    labels = ["GO", "HOUSE", "MOTHER", "WE"]
    inc = G.incumbents(texts, r10, labels, n=2)
    # the official selection only: "mother's" is unmatched there and "we" is a stop word, so D20-like incumbents are go and house
    assert inc == sorted(["go", "house"], key=lambda e: hashlib.sha256(e.encode()).hexdigest())
    with pytest.raises(SystemExit, match="fewer than"):
        G.incumbents(texts, r10, labels, n=5)


def test_letters_never_carry_a_label_and_real_letters_never_read_test():
    assert G.label_for("letters", "i", ["I", "A"]) is None and G.label_for("candidates", "go", ["GO"]) == "GO"
    m = dict(records=[dict(corpus=G.ASLLVD, partition=p, text=t, sign=f"{p}{t}") for p, t in
                      (("train", "A"), ("train", "b"), ("val", "c"), ("test", "d"), ("train", "hello"), ("val", "ab"))]
             + [dict(corpus="rit-text-r6", partition="train", text="e", sign="x")])
    out = G.letter_records(m)
    assert [l for l, _ in out["train"]] == ["a", "b"] and [l for l, _ in out["heldout"]] == ["c"]


def test_entries_are_in_one_order_and_sharded_disjointly():
    lists = dict(lists=dict(candidates={"b": 1., "a": 2.}, incumbents={"z": 1.}, targets={}, letters={"q": 1.}))
    rows = G.entries_of(lists)
    assert rows == [("candidates", "a", 2.), ("candidates", "b", 1.), ("incumbents", "z", 1.), ("letters", "q", 1.)]
    parts = [G.shard_of(rows, s, 3) for s in range(3)]
    assert sorted(sum(parts, [])) == sorted(rows) and sum(map(len, parts)) == len(rows)


# ---- the gate's decisions ------------------------------------------------------------------------------------------------------

def row(part, entry, *, label="L", ranks=(1,) * 16, v2=(1,) * 16, chosen=0, agreement=1., samples=16, handshapes=None):
    out = dict(part=part, entry=entry, label=label, ranks=list(ranks), v2_ranks=list(v2), chosen=chosen, agreement=agreement, samples=samples)
    if handshapes is not None:
        out["handshapes"] = handshapes
    return out


def toy(n_inc=200, smoke=False):
    """Lists and merged rows: incumbents with v2 R5 spread 0..1 and agreement 1..2; candidates that pass and fail each check."""
    rng = np.random.default_rng(0)
    inc = {}
    for k in range(n_inc):
        good = int(round(16 * (k + 1) / n_inc))
        inc[f"inc{k:03d}"] = row("incumbents", f"inc{k:03d}", v2=[1] * good + [50] * (16 - good), agreement=1. + k / n_inc)
    cands = {
        "good": row("candidates", "good"),
        "g0": row("candidates", "g0", label=None),
        "g1": row("candidates", "g1", ranks=[1] * 7 + [50] * 9),
        "g2": row("candidates", "g2", ranks=[50] + [1] * 15, chosen=0),
        "g3": row("candidates", "g3", v2=[50] * 16),
        "g4": row("candidates", "g4", agreement=5.),
        "edge": row("candidates", "edge", ranks=[1] * 8 + [50] * 8),
    }
    targets = {"five": row("targets", "five", ranks=[1] * 8 + [50] * 8), "can": row("targets", "can", label=None),
               "what": row("targets", "what", ranks=[1] * 7 + [50] * 9)}
    letters = {c: row("letters", c, label=None, handshapes=[list(rng.normal(size=4)) for _ in range(16)]) for c in "ab"}
    lists = dict(smoke=smoke, lists=dict(candidates={e: 1. for e in cands}, incumbents={e: 1. for e in inc}, targets={e: 1. for e in targets},
                                         letters={c: 1. for c in letters}),
                 stored_r5={"we": .133, "that": .953, "here": .5, "nothing": None})
    merged = dict(candidates=cands, incumbents=inc, targets=targets, letters=letters)
    real = dict(features=dict(train={}, heldout={}))
    return lists, merged, real


def test_the_gate_admits_only_what_passes_g0_to_g4():
    lists, merged, real = toy()
    gate = G.gate_verdict(lists, merged, real)
    assert not gate["void"]
    assert gate["admitted"] == {"good": 1., "edge": 1.}                  # R5 exactly 0.5 passes G1 (>=)
    assert gate["admitted_sha256"] == G.canonical_sha256(gate["admitted"])
    for e, check in (("g0", "G0_label_and_samples"), ("g1", "G1_v3d_reliability"), ("g2", "G2_chosen_recognised"), ("g3", "G3_v2_reliability"),
                     ("g4", "G4_draw_agreement")):
        assert gate["candidates"][e]["admitted"] is False and check in gate["candidates"][e]["failed"], e
    assert abs(gate["anchors"]["agreement"] - np.quantile([1. + k / 200 for k in range(200)], .9)) < 1e-12
    assert gate["anchors"]["v2_r5"] == pytest.approx(np.quantile([round(16 * (k + 1) / 200) / 16 for k in range(200)], .1))


def test_free_fix_targets_pass_g1_on_stored_r5_first_else_the_gates_16_labelled_samples():
    lists, merged, real = toy()
    gate = G.gate_verdict(lists, merged, real)
    assert gate["fix_targets"] == ["five", "here", "that"]
    assert gate["targets"]["we"] == dict(source="stored", r5=.133, passes=False)
    assert gate["targets"]["nothing"]["passes"] is False and gate["targets"]["can"]["passes"] is False
    assert gate["targets"]["what"]["source"] == "gate" and gate["targets"]["what"]["passes"] is False
    lists["stored_r5"]["five"] = .2                                    # the stored value wins even when the job's samples pass
    assert "five" not in G.gate_verdict(lists, merged, real)["fix_targets"]
    from signtranslator.generation.vocabulary_expansion import GATE
    short = dict(merged["targets"]["five"], ranks=[1] * 15)              # not 16 samples: no G1
    assert G.target_g1("five", {}, short, dict(GATE))["passes"] is False


def test_too_few_anchored_incumbents_or_other_sample_counts_void_the_gate():
    lists, merged, real = toy(n_inc=150)
    gate = G.gate_verdict(lists, merged, real)
    assert gate["void"] and gate["admitted"] == {} and gate["fix_targets"] == [] and not gate["spelling_allowed"]
    lists, merged, real = toy()
    merged["candidates"]["good"]["samples"] = 4
    assert G.gate_verdict(lists, merged, real)["void"]
    lists, merged, real = toy(n_inc=3, smoke=True)                         # a smoke: anchors from its three incumbents
    assert not G.gate_verdict(lists, merged, real)["void"]


def test_spelling_follows_the_letter_check_and_the_name_list_is_empty_without_it():
    lists, merged, real = toy()
    gate = G.gate_verdict(lists, merged, real, names=[dict(id="x", word="john")])
    assert gate["spelling_allowed"] is False and gate["names"] == [] and gate["names_sha256"] == G.canonical_sha256([])
    rng = np.random.default_rng(1)
    letters = "abcdefghijklmnopqrstuvwxyz"
    centre = {c: rng.normal(size=4) * 10 for c in letters}
    real = dict(features=dict(train={c: [list(centre[c] + rng.normal(size=4) * .5) for _ in range(3)] for c in letters},
                              heldout={c: [list(centre[c] + rng.normal(size=4) * .5)] for c in letters[:9]}))
    merged["letters"] = {c: row("letters", c, label=None, handshapes=[list(centre[c] + rng.normal(size=4) * .2) for _ in range(16)]) for c in letters}
    lists["lists"]["letters"] = {c: 1. for c in letters}
    gate = G.gate_verdict(lists, merged, real, names=[dict(id="x", word="john")])
    assert gate["letters"]["valid"] and isinstance(gate["letters_passing"], list)
    assert gate["names"] == ([dict(id="x", word="john")] if gate["spelling_allowed"] else [])


def test_the_expansion_options_of_a_stored_gate():
    assert G.expansion_options(dict(void=True), {}, ()) == {}
    gate = dict(void=False, fix_targets=["not", "that"], admitted={}, spelling_allowed=False, letters_passing=["a"])
    opts = G.expansion_options(gate, {"counts": {}}, {"x"})
    assert opts == dict(contractions=True, digits=True, fix_targets=frozenset({"not", "that"}), extra_vocab=None)
    gate.update(admitted={"different": 1.2}, spelling_allowed=True)
    opts = G.expansion_options(gate, {"counts": {}}, {"x"})
    assert opts["extra_vocab"] == {"different": 1.2} and opts["spelling"]["letters"] == ["a"] and opts["spelling"]["no_sign"] == frozenset({"x"})
    assert "rare" not in opts["spelling"]                                  # names only (the default)


# ---- merge, upload ---------------------------------------------------------------------------------------------------------------

def shard(k, n, rows, **kw):
    return dict(dict(shard=k, shards=n, rows=rows, lists_sha256="L", code_digest="C", environment=dict(gpu="g"), samples=16, draw=200), **kw)


def test_the_merge_needs_every_shard_one_code_and_every_entry_once():
    lists = dict(lists=dict(candidates={"a": 1.}, incumbents={"b": 1.}, targets={}, letters={"c": 1.}))
    rows = [row("candidates", "a"), row("incumbents", "b"), row("letters", "c")]
    merged = G.merge_shards([shard(0, 2, rows[:2]), shard(1, 2, rows[2:])], lists)
    assert sorted(merged["candidates"]) == ["a"] and sorted(merged["letters"]) == ["c"]
    with pytest.raises(SystemExit, match="not 0..1"):
        G.merge_shards([shard(0, 2, rows)], lists)
    with pytest.raises(SystemExit, match="code_digest"):
        G.merge_shards([shard(0, 2, rows[:2]), shard(1, 2, rows[2:], code_digest="D")], lists)
    with pytest.raises(SystemExit, match="two shards"):
        G.merge_shards([shard(0, 2, rows[:2]), shard(1, 2, rows[1:])], lists)
    with pytest.raises(SystemExit, match="of 1 entries"):
        G.merge_shards([shard(0, 2, rows[:1]), shard(1, 2, rows[2:])], lists)


def test_uploads_put_gate_json_last():
    rels = ["gate.json", "shards/run-shard-1.json", "inputs/letters-real.json", "inputs/lists.json", "shards/run-shard-0.json"]
    assert sorted(rels, key=G.upload_rank) == ["inputs/lists.json", "shards/run-shard-0.json", "shards/run-shard-1.json",
                                               "inputs/letters-real.json", "gate.json"]


def test_preflight_refuses_a_standing_gate_or_a_stray_key(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    monkeypatch.setattr(G, "open_store", lambda spec: G.GuardedStore(inner))
    monkeypatch.setattr(G, "code_digest", lambda: "d" * 64)
    inner.put(f"{G.PREFIX}/runs/20261222T000000Z/inputs/lists.json", b"{}")
    inner.put(f"{G.PREFIX}/smoke/x/gate.json", b"{}")
    assert G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX)) == 0
    inner.put(f"{G.PREFIX}/shards/run-shard-0.json", b"{}")
    with pytest.raises(SystemExit, match="outside"):
        G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX))
    (tmp_path / "s" / G.PREFIX / "shards/run-shard-0.json").unlink()
    inner.put(f"{G.PREFIX}/gate.json", b"{}")
    with pytest.raises(SystemExit, match="measured once"):
        G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX))


# ---- features of a sample --------------------------------------------------------------------------------------------------------

def test_gate_track_and_handshape_read_the_dominant_hand_over_the_core():
    from tests.test_generation_signing_space import signer_state
    s = signer_state(3, frames=40, amplitude=.5)
    t = G.gate_track(s)
    assert t is not None and t.shape[1] == 3 + 90 and len(t) >= 2
    h = G.handshape(s)
    lo, hi = G.core_frames(s)
    assert h.shape == (90,) and np.allclose(h, s.channels["right_hand"].values.reshape(40, -1)[lo:hi + 1].mean(0))
    a = G.agreement_of([s, s])
    assert a == pytest.approx(0.)                                          # identical samples agree perfectly
    assert G.agreement_of([s]) is None
    b = G.agreement_of([s, signer_state(4, frames=40, amplitude=.5)])
    assert b > 0


# ---- mutants of the gating code: each must break the battery ---------------------------------------------------------------------

MUTANTS = [
    ('        return dict(source="stored", r5=value, passes=value is not None and value >= rule["v3d_r5"])',
     '        return dict(source="stored", r5=value, passes=value is not None and value > rule["v3d_r5"])'),
    ('    if entry in stored:', '    if False:'),
    ('    value = r5(ranks, rule["top"]) if row.get("label") and len(ranks) == rule["samples"] else None',
     '    value = r5(ranks, rule["top"]) if len(ranks) == rule["samples"] else None'),
    ('    if len(usable) < need:', '    if len(usable) < 2:'),
    ('    if wrong:\n        void.append', '    if False:\n        void.append'),
    ('    fix_targets = sorted(e for e, t in targets.items() if t["passes"])', '    fix_targets = sorted(targets)'),
    ('        out["names"] = names if out["spelling_allowed"] else []', '        out["names"] = names'),
    ('    if gate.get("void"):\n        return {}', '    if False:\n        return {}'),
    ('                extra_vocab=dict(gate["admitted"]) or None)', '                extra_vocab=None)'),
    ('    if gate.get("spelling_allowed") or force_spelling:', '    if True:'),
    ('    return None if part == "letters" else entry_label(entry, labels)', '    return entry_label(entry, labels)'),
    ('    if not round20_allowed(key) or DENIED_RUNS.match(key):', '    if not round20_allowed(key):'),
    ('    return any(key == a or (a.endswith("/") and key.startswith(a)) for a in ALLOWED_ROUND20)', '    return True'),
]


def battery(mod) -> bool:
    try:
        lists, merged, real = toy()
        gate = mod.gate_verdict(lists, merged, real, names=[dict(id="x", word="john")])
        assert gate["admitted"] == {"good": 1., "edge": 1.} and gate["fix_targets"] == ["five", "here", "that"] and gate["names"] == []
        assert mod.target_g1("five", {"five": .5}, None, dict(samples=16, top=5, v3d_r5=.5))["passes"] is True
        assert mod.target_g1("five", {"five": .2}, row("targets", "five"), dict(samples=16, top=5, v3d_r5=.5))["passes"] is False
        assert mod.target_g1("can", {}, row("targets", "can", label=None), dict(samples=16, top=5, v3d_r5=.5))["passes"] is False
        assert mod.gate_verdict(*toy(n_inc=150))["void"]
        l2, m2, r2 = toy()
        m2["candidates"]["good"]["samples"] = 4
        assert mod.gate_verdict(l2, m2, r2)["void"]
        assert mod.expansion_options(dict(void=True), {}, ()) == {}
        o = mod.expansion_options(dict(void=False, fix_targets=["not"], admitted={"x": 1.}, spelling_allowed=False, letters_passing=[]), {}, ())
        assert o["extra_vocab"] == {"x": 1.} and "spelling" not in o
        assert mod.label_for("letters", "i", ["I"]) is None
        assert not mod.round20_allowed(f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json")
        store = mod.GuardedStore(types.SimpleNamespace(get=lambda k: b"", exists=lambda k: True, list=lambda p: []))
        try:
            store.get("training-runs/back-translator-kp2d-uwb-ft-v1/best.json")
            return False
        except SystemExit:
            pass
        return True
    except (AssertionError, SystemExit, KeyError, TypeError):
        return False


def module_from(source: str):
    mod = types.ModuleType("vocab_gate_mutant")
    mod.__file__ = str(ROOT / "scripts/vocab_gate.py")
    exec(compile(source, "vocab_gate_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_gate_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))


# ---- the job ---------------------------------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_guards():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ('EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}', 'measure "$OUT/smoke" 4 --smoke', 'run preflight --prefix "$D"', 'measure "$OUT/full" 16',
                   '--prefix "$D/runs/$RUN"', 'mv "$OUT/full/gate.json" "$OUT/gate/gate.json"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-28800}',
                   '"$D/partial/$RUN"', '> "$W/quiet/run-$s.log" 2>&1', 'VOCAB-GATE-DONE'):
        assert needle in job, needle
    smoke, full = job.index('measure "$OUT/smoke"'), job.index('measure "$OUT/full"')
    assert smoke < job.index("run preflight") < full
    assert job.index('upload --out-dir "$OUT/full"') < job.index('upload --out-dir "$OUT/gate"')     # gate.json last
