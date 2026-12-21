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
    with pytest.raises(SystemExit, match="environment"):                        # another GPU or library for one shard (A14)
        G.merge_shards([shard(0, 2, rows[:2]), shard(1, 2, rows[2:], environment=dict(gpu="other"))], lists)
    with pytest.raises(SystemExit, match="two shards"):
        G.merge_shards([shard(0, 2, rows[:2]), shard(1, 2, rows[1:])], lists)
    with pytest.raises(SystemExit, match="of 1 entries"):
        G.merge_shards([shard(0, 2, rows[:1]), shard(1, 2, rows[2:])], lists)


def test_uploads_put_gate_json_last():
    rels = ["gate.json", "shards/run-shard-1.json", "inputs/letters-real.json", "inputs/lists.json", "shards/run-shard-0.json"]
    assert sorted(rels, key=G.upload_rank) == ["inputs/lists.json", "shards/run-shard-0.json", "shards/run-shard-1.json",
                                               "inputs/letters-real.json", "gate.json"]


def test_preflight_refuses_a_void_a_stray_key_or_a_standing_gate(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    monkeypatch.setattr(G, "open_store", lambda spec: G.GuardedStore(inner))
    monkeypatch.setattr(G, "code_digest", lambda: "d" * 64)
    inner.put(f"{G.PREFIX}/runs/20261222T000000Z/inputs/lists.json", b"{}")
    inner.put(f"{G.PREFIX}/smoke/x/gate.json", b"{}")
    assert G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX)) == 0      # a smoke gate is not the gate
    inner.put(f"{G.PREFIX}/gate.json", b"{}")
    with pytest.raises(SystemExit, match="gate is done"):                              # a standing gate: nothing measured again
        G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX))
    partial_run(inner, "20261222T020000Z")                                             # unless a failed run waits to be finished
    assert G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX)) == 0
    for k in store_keys(inner, f"{G.PREFIX}/partial/"):
        (tmp_path / "s" / k).unlink()
    (tmp_path / "s" / G.PREFIX / "gate.json").unlink()
    inner.put(f"{G.PREFIX}/shards/run-shard-0.json", b"{}")
    with pytest.raises(SystemExit, match="outside"):
        G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX))
    (tmp_path / "s" / G.PREFIX / "shards/run-shard-0.json").unlink()
    inner.put(f"{G.PREFIX}/void/gate-20261222T010000Z.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        G.run_preflight(types.SimpleNamespace(store="x", prefix=G.PREFIX))


# ---- A2: a rerun never makes a second gate ------------------------------------------------------------------------------------------

def store_keys(inner, prefix):
    return list(inner.list(prefix))


def partial_run(inner, run, shards=(0, 1), n=2, digest="d" * 64):
    base = f"{G.PREFIX}/partial/{run}/full"
    inner.put(f"{base}/inputs/lists.json", b'{"lists": 1}')
    inner.put(f"{base}/inputs/letters-real.json", b'{"real": 1}')
    for k in shards:
        inner.put(f"{base}/shards/run-shard-{k}.json", json.dumps(dict(shard=k, shards=n, code_digest=digest)).encode())
    inner.put(f"{G.PREFIX}/partial/{run}/smoke/inputs/lists.json", b"{}")


def test_a_failed_runs_complete_shards_are_finished_not_measured_again(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    monkeypatch.setattr(G, "open_store", lambda spec: G.GuardedStore(inner))
    monkeypatch.setattr(G, "code_digest", lambda: "d" * 64)
    args = lambda: types.SimpleNamespace(store="x", prefix=G.PREFIX, out_dir=str(tmp_path / "o"), run_file=str(tmp_path / "run.txt"))  # noqa: E731
    assert G.run_recover(args()) == 4                                           # nothing stored: measure
    partial_run(inner, "20261222T020000Z", shards=(0,))                          # incomplete: not finished from
    assert G.run_recover(args()) == 4 and list(G.complete_partials(G.GuardedStore(inner))) == []
    partial_run(inner, "20261222T030000Z")
    partial_run(inner, "20261222T040000Z")
    assert list(G.complete_partials(G.GuardedStore(inner))) == ["20261222T030000Z", "20261222T040000Z"]
    assert G.run_recover(args()) == 0 and (tmp_path / "run.txt").read_text() == "20261222T030000Z"       # the earliest: first read stands
    assert sorted(str(q.relative_to(tmp_path / "o")) for q in (tmp_path / "o").rglob("*.json")) == [
        "inputs/letters-real.json", "inputs/lists.json", "shards/run-shard-0.json", "shards/run-shard-1.json"]
    inner2 = store_at(tmp_path / "b")
    partial_run(inner2, "20261222T030000Z", digest="e" * 64)
    monkeypatch.setattr(G, "open_store", lambda spec: G.GuardedStore(inner2))
    with pytest.raises(SystemExit, match="other|not this code"):
        G.run_recover(types.SimpleNamespace(store="x", prefix=G.PREFIX, out_dir=str(tmp_path / "o2"), run_file=str(tmp_path / "r2.txt")))


def test_a_reruns_gate_must_be_byte_identical_or_the_gate_is_void(tmp_path, monkeypatch):
    inner = store_at(tmp_path)
    monkeypatch.setattr(G, "open_store", lambda spec: G.GuardedStore(inner))
    monkeypatch.setattr(G, "code_digest", lambda: "d" * 64)
    mine = tmp_path / "gate.json"
    mine.write_bytes(b'{"admitted": {}}')
    ns = lambda: types.SimpleNamespace(store="x", prefix=G.PREFIX, gate=str(mine), run="20261222T050000Z")  # noqa: E731
    assert G.run_compare_gate(ns()) == 0                                         # none stored: upload it
    inner.put(f"{G.PREFIX}/gate.json", b'{"admitted": {}}')
    assert G.run_compare_gate(ns()) == 5 and not G.gate_voids(G.GuardedStore(inner))     # identical: nothing to upload
    mine.write_bytes(b'{"admitted": {"x": 1}}')
    assert G.run_compare_gate(ns()) == 3
    assert G.gate_voids(G.GuardedStore(inner)) == [f"{G.PREFIX}/void/gate-20261222T050000Z.json"]
    assert inner.get(f"{G.PREFIX}/gate.json") == b'{"admitted": {}}'            # the stored gate is never replaced
    import stacked_read as S
    gate = dict(kind=G.PROBE, void=False, admitted={})
    inner.put(G.GATE_KEY, json.dumps(gate).encode())
    loaded = S.load_gate(inner)
    assert loaded["void"] is True and loaded["void_markers"]                    # every reader counts it void
    assert not S.vocabulary_lever(dict(loaded, smoke=False, draw=G.GATE_DRAW, samples=16, fresh_set=dict(sha256=S.SET_SHA)))


def test_gate_json_holds_no_run_stamp():
    assert '--run "$RUN"' not in JOB.read_text().split("gate() {")[1].split("}")[0]
    update = SOURCE.split("    gate.update(smoke=lists")[1].split("write_report_once")[0]
    assert "run" not in update.replace("recipe", "").replace("code_digest", "")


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
    ('    totals = {e: int(r.get("samples") or len(r.get("handshapes") or [])) for e, r in rows.items()}',
     '    totals = {e: len([h for h in r.get("handshapes") or [] if h is not None]) for e, r in rows.items()}'),
    ('    return [r["text"] for r in d20["records"] if r["sign"] not in signs and text_key(r["text"]) not in texts]',
     '    return [r["text"] for r in d20["records"] if r["sign"] not in signs]'),
    ('    if store.get(key) == mine:', '    if True:'),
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
        # A1: missing handshapes are misses
        l3, m3, _ = toy()
        centre, real3, sample = letter_fixture()
        m3["letters"] = {c: row("letters", c, label=None, handshapes=[sample[c]] * 16) for c in centre}
        m3["letters"]["a"] = row("letters", "a", label=None, handshapes=[sample["a"]] * 2 + [None] * 14)
        l3["lists"]["letters"] = {c: 1. for c in centre}
        g3 = mod.gate_verdict(l3, m3, real3)
        assert "a" not in g3["letters_passing"] and "b" in g3["letters_passing"]
        # A3: by clip and by text
        d20 = dict(records=[dict(sign=f"s{i}", text=t) for i, t in enumerate(["A dog.", "x", "a DOG", "y"] + [f"z{i}" for i in range(259)])])
        assert mod.nonrater_texts(d20, dict(states=[dict(sign="s0")] + [dict(sign=f"s{i}") for i in range(4, 263)])) == ["x", "y"]
        # A2: a different rerun gate is void
        mem = {f"{mod.PREFIX}/gate.json": b"A"}
        fake = types.SimpleNamespace(get=lambda k: mem[k], exists=lambda k: k in mem, list=lambda p: [k for k in mem if k.startswith(p)],
                                     put=lambda k, b: mem.__setitem__(k, b))
        import tempfile
        with tempfile.TemporaryDirectory() as t, pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "open_store", lambda spec: mod.GuardedStore(fake))
            mp.setattr(mod, "code_digest", lambda: "d" * 64)
            Path(t, "g.json").write_bytes(b"B")
            assert mod.run_compare_gate(types.SimpleNamespace(store="x", prefix=mod.PREFIX, gate=str(Path(t, "g.json")), run="r")) == 3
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
                   '--prefix "$D/runs/$SOURCE_RUN"', 'run recover --prefix "$D"', 'run compare-gate --prefix "$D"', 'mv "$OUT/full/gate.json" "$OUT/gate/gate.json"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-28800}',
                   '"$D/partial/$RUN"', '> "$W/quiet/run-$s.log" 2>&1', 'VOCAB-GATE-DONE'):
        assert needle in job, needle
    smoke, full = job.index('measure "$OUT/smoke"'), job.index('measure "$OUT/full"')
    assert smoke < job.index("run preflight") < full
    assert job.index('upload --resume --out-dir "$OUT/full"') < job.index('upload --out-dir "$OUT/gate"')     # gate.json last
    assert job.index("run recover") < job.index('measure "$OUT/full" 16') < job.index("run compare-gate") < job.index('upload --out-dir "$OUT/gate"')



def letter_fixture():
    """26 letters whose real train clips are 2.0 apart (so the copy threshold is 2.0) and whose generated samples sit 2.5 off their
    centroid, nearest their own letter and no copy; held-out clips at their centroids."""
    centre = {c: np.eye(4)[k % 4] * (10 + 3 * k) for k, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
    step = np.ones(4)
    off = np.array([1., -1., 0., 0.]) / np.sqrt(2) * 2.5
    real = dict(features=dict(train={c: [list(v), list(v + step)] for c, v in centre.items()},
                              heldout={c: [list(v + step / 2)] for c, v in centre.items() if c in "defghiklm"}))
    sample = {c: list(v + step / 2 + off) for c, v in centre.items()}
    return centre, real, sample


# ---- A3: the rater draw is left out; A20: incumbents by sha256; A12: the lexicon never reads c00 ----------------------------------

def test_the_rater_draws_texts_are_left_out_by_clip_and_by_text():
    d20 = dict(records=[dict(sign=f"s{i}", text=t) for i, t in enumerate(["A dog.", "The cat runs.", "a DOG", "Fresh one."] + [f"x{i}" for i in range(259)])])
    export = dict(states=[dict(sign="s0")] + [dict(sign=f"s{i}") for i in range(4, 263)])
    assert G.nonrater_texts(d20, export) == ["The cat runs.", "Fresh one."]          # s2 shares s0's text
    with pytest.raises(SystemExit, match="260"):
        G.nonrater_texts(d20, dict(states=export["states"][:-1]))
    assert G.RATER_EXPORT[0] in G.ALLOWED_ROUND20 and G.NONRATER_SENTENCES == 239


def test_incumbents_are_ordered_by_sha256_not_by_name():
    words = ["apple", "banana", "cherry", "dog", "egg", "fish", "goat", "house"]
    r10 = {w: 1. for w in words}
    by_sha = sorted(words, key=lambda e: hashlib.sha256(e.encode()).hexdigest())
    assert by_sha[:3] != sorted(words)[:3]
    assert G.incumbents([" ".join(words)], r10, [w.upper() for w in words], n=3) == by_sha[:3]


def test_the_spelling_lexicon_reads_how2sign_train_without_c00():
    m10 = dict(records=[dict(corpus=G.H2S, partition="train", signer_component="c02", text="We met Zorbo there."),
                        dict(corpus=G.H2S, partition="train", signer_component="c00", text="We met Quixa there."),
                        dict(corpus=G.H2S, partition="val", signer_component="c01", text="We met Plimp there.")])
    m14 = dict(records=[])
    import signtranslator.generation.compositional as C
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, "isolated_corpora", lambda m: ())
        mp.setattr(C, "training_vocabulary", lambda m, c: {})
        lexicon, no_sign = G.spelling_inputs(m10, m14, b"EntryID,LemmaID\nhouse_1,house\n")
    assert "zorbo" in lexicon["counts"] and "quixa" not in lexicon["counts"] and "plimp" not in lexicon["counts"]
    assert "house" in no_sign


# ---- A1, and the letter check's and G4's boundaries (A06, A23, A24) -------------------------------------------------------------

def test_a_letter_is_judged_over_all_its_samples():
    lists, merged, _ = toy()
    centre, real, sample = letter_fixture()
    merged["letters"] = {c: row("letters", c, label=None, handshapes=[sample[c]] * 16) for c in centre}
    lists["lists"]["letters"] = {c: 1. for c in centre}
    gate = G.gate_verdict(lists, merged, real)
    assert gate["letters"]["valid"] and gate["spelling_allowed"] and "a" in gate["letters_passing"]
    merged["letters"]["a"] = row("letters", "a", label=None, handshapes=[sample["a"]] * 2 + [None] * 14)    # 2 of 16 measured, both right
    gate = G.gate_verdict(lists, merged, real)
    assert gate["letters"]["per_letter"]["a"] == .125 and "a" not in gate["letters_passing"] and "b" in gate["letters_passing"]
    from signtranslator.generation.vocabulary_expansion import letter_check
    assert letter_check({"a": [np.zeros(2), np.ones(2)]}, {}, {"a": [np.zeros(2)]}, totals={"a": 4})["per_letter"]["a"] == .25
    with pytest.raises(ValueError):
        letter_check({"a": [np.zeros(2), np.ones(2)]}, {}, {"a": [np.zeros(2)] * 3}, totals={"a": 2})


def test_agreement_equal_to_its_anchor_passes_g4():
    from signtranslator.generation.vocabulary_expansion import gate_entry
    rec = dict(label="L", ranks=[1] * 16, chosen=0, v2_ranks=[1] * 16, agreement=1.5)
    assert gate_entry(rec, dict(v2_r5=.5, agreement=1.5))["checks"]["G4_draw_agreement"] is True
    assert gate_entry(dict(rec, agreement=1.5000001), dict(v2_r5=.5, agreement=1.5))["checks"]["G4_draw_agreement"] is False
    assert gate_entry(dict(rec, agreement=None), dict(v2_r5=.5, agreement=1.5))["checks"]["G4_draw_agreement"] is False      # missing fails


def test_the_letter_checks_boundaries():
    from signtranslator.generation.vocabulary_expansion import letter_check
    train = {"a": [np.array([0., 0.]), np.array([0., .2])], "b": [np.array([10., 0.]), np.array([10., .2])]}
    # held-out accuracy exactly 0.5 is valid (>=)
    held = {"a": [np.array([0., .1])], "b": [np.array([0., .1])]}
    out = letter_check(train, held, {"a": [np.array([0., 5.])] * 4})
    assert out["real_accuracy"] == .5 and out["valid"] is True
    # exactly half the samples copies: not fewer than half, so the letter fails (<)
    near, far = np.array([0., .2]), np.array([0., 5.])
    out = letter_check(train, held, {"a": [near, near, far, far]})
    assert out["per_letter"]["a"] == 1. and out["copy_share"]["a"] == .5 and "a" not in out["passing"]
    out = letter_check(train, held, {"a": [near, far, far, far]})
    assert out["copy_share"]["a"] == .25 and "a" in out["passing"]


def test_the_smoke_keeps_three_letters_with_two_train_clips_each(monkeypatch, tmp_path):
    """The pod's smoke (2026-12-21 15:24) failed: the first 6 train rows were 6 letters with one clip each, and the copy threshold needs
    a letter with two train clips. The smoke now keeps three letters with two clips each, so the full verdict path runs in the smoke."""
    rows = [(l, dict(id=f"{l}{i}")) for l in "abcdefg" for i in range(1 if l in "abd" else 3)]
    monkeypatch.setattr(G, "letter_records", lambda m10: {"train": rows, "heldout": rows[:2]})
    monkeypatch.setattr(G, "manifest_at", lambda store, key: None)
    monkeypatch.setattr(G, "open_store", lambda spec: None)
    import s2_lib
    monkeypatch.setattr(s2_lib, "load_states", lambda store, recs: [r["id"] for r in recs])
    monkeypatch.setattr(G, "handshape", lambda state: [float(len(state))])
    out = tmp_path / "lr.json"
    assert G.run_letters_real(types.SimpleNamespace(store="x", smoke=True, output_file=str(out))) == 0
    train = json.loads(out.read_text())["features"]["train"]
    assert sorted(train) == ["c", "e", "f"] and all(len(v) == 2 for v in train.values())
    from signtranslator.generation.vocabulary_expansion import copy_threshold, LETTER_CHECK
    assert copy_threshold(train, LETTER_CHECK["copy_quantile"]) is not None
