"""The stacked candidate read (scripts/stacked_read.py, runpod/fleet/stacked_read.sh, reports/stacked_read_rule.md, a DRAFT): the rule gate, the
fresh set's eligibility, the base and each lever mechanical from stored verdicts (refusals when one is missing), the forms and ablation rows,
the units (draws, or groups with consensus), the primary and every guard, adoption and superiority, void and refusals, consensus picks, the
per-draw control, the pod's reproduction check, first read stands and the upload order, mutants of the decision and gating code, and the job.
No R2, no GPU, no instrument."""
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
import stacked_read as X  # noqa: E402

JOB = ROOT / "runpod/fleet/stacked_read.sh"
SOURCE = (ROOT / "scripts/stacked_read.py").read_text()
DECLARED = "a" * 64
PLACE = dict(gpu="NVIDIA L40S", python="3.12")


# ---- the rule and the constants ---------------------------------------------------------------------------------------------------

def test_the_committed_rule_is_a_draft_or_declared_and_a_read_checks_it(tmp_path):
    text = X.RULE.read_text()
    head = text[:4000]
    sha = hashlib.sha256(text.encode()).hexdigest()
    if "not yet declared" in head:                                   # before the declaration: any SHA refuses
        assert "DRAFT" in head and X.declared_time() is None
        with pytest.raises(SystemExit):
            X.check_declared(sha)
    else:                                                            # after it: one stamp, accepted only with its own SHA
        assert "draft" not in head.lower() and len(X.DECLARED_LINE.findall(head)) == 1 and X.declared_time() is not None
        assert X.check_declared(sha) == sha
        with pytest.raises(SystemExit):
            X.check_declared("0" * 64)
    with pytest.raises(SystemExit, match="STK_DECLARED"):
        X.check_declared(None)
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n**Declared 2026-12-22 03:00 UTC**\n")
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha and X.declared_time(rule) == "2026-12-22 03:00 UTC"


def test_the_rule_names_its_figures_and_pins():
    text = X.RULE.read_text()
    for figure in (X.SET_SHA, "−0.015 nats", "−0.50", "−0.02", "10,000", "201–232", "359", "envelope", "0.014", "f83f419c", "913593177629f5adc04aca2781d4e3c1fec466de",
                   "49ce09bc", "6974542d", "cd78068d", "draw 200", "963 entries", "$5.45", "independent review before it runs", "239 D20 sentences"):
        assert figure in text, figure
    assert (X.NI_MARGIN, X.SPECIFIC_MARGIN, X.BLEU_MARGIN, X.SPOT_FLOOR, X.ALPHA, X.BOOT) == (.015, .015, .5, -.02, .025, 10000)


def test_draws_groups_and_pods_are_fresh_and_partition_each_other():
    import w5_variant_verdict as V
    import vocab_gate as G
    assert X.DRAWS == tuple(range(201, 233)) and sorted(sum(map(list, X.PODS.values()), [])) == list(X.DRAWS)
    assert all(len(d) == 8 for d in X.PODS.values())
    assert sorted(sum(map(list, X.GROUPS.values()), [])) == list(X.DRAWS) and all(len(d) == 8 for d in X.GROUPS.values()) and len(X.GROUPS) == 4
    assert X.GROUPS[1] == tuple(range(201, 209)) and X.GROUPS[4] == tuple(range(225, 233))
    used = set(range(1, 9)) | set(V.DRAWS) | set(range(101, 125)) | {G.GATE_DRAW, X.SMOKE_DRAW}
    assert not used & set(X.DRAWS) and len({G.GATE_DRAW, X.SMOKE_DRAW}) == 2


def test_the_pins_are_the_declared_reads():
    import w2b_finger_read as W2B
    assert X.W2B_RULE_SHA == hashlib.sha256((ROOT / "reports/w2b_finger_rule.md").read_bytes()).hexdigest()
    assert X.CONSENSUS_DECLARED.startswith("9135931") and W2B.W5_DECLARED.startswith("49ce09bc")
    assert X.A10_CACHE == W2B.SMOKE_CACHE and X.A10_SHARD == W2B.SMOKE_SHARD and X.W5_VERDICT == W2B.W5_VERDICT
    assert X.W2B_VERDICT == f"{W2B.PREFIX}/verdict.json"


# ---- the fresh set -------------------------------------------------------------------------------------------------------------

def test_eligibility_drops_repeats_read_texts_and_how2sign_texts_in_id_order():
    rows = [dict(id=str(i), sentence=t, domain="wikinews") for i, t in
            ((3, "A cat sat."), (1, "Read by G4."), (2, "a CAT sat"), (10, "On a How2Sign text."), (4, "Fresh here."), (5, ""))]
    from round20_lib import text_key
    out, counts = X.eligible_sentences(rows, {text_key("Read by G4.")}, {text_key("on a how2sign text")})
    assert [r["id"] for r in out] == ["2", "4"]            # "2" holds the text first; "3" repeats it
    assert counts == dict(rows=6, duplicate=1, read_by_g4=1, how2sign=1, empty=1, eligible=2)
    p = X.set_payload(out, counts)
    assert [r["id"] for r in p["records"]] == ["flores-dev-2", "flores-dev-4"] and "devtest unused" in p["rule"]


# ---- levers from stored verdicts -----------------------------------------------------------------------------------------------

def w5(adopted=None, void=False):
    import w2b_finger_read as W2B
    return dict(kind="w5-variant-verdict", declared=W2B.W5_DECLARED, adopted=adopted, void=void)


def w2b(adopted="E", base="v1", void=False, sha=None):
    return dict(kind="w2b-finger-read-verdict", declared_rule_sha256=sha or X.W2B_RULE_SHA, base_arm=base, adopted=adopted, void=void)


def cons(outcome="candidate", base="v1", void=False, declared=None, digest=X.CONSENSUS_REVIEWED_DIGEST):
    out = dict(kind="levers23-w5-verdict", declared=declared or X.CONSENSUS_DECLARED, decision_arm=base, void=void, lever2=dict(outcome=outcome),
               code_digest=digest)
    return {k: v for k, v in out.items() if v is not None}


def gate(void=False, **kw):
    import vocab_gate as G
    g = dict(kind=G.PROBE, smoke=False, draw=G.GATE_DRAW, samples=16, void=void, admitted={"different": 1.}, fresh_set=dict(sha256=X.SET_SHA),
             fix_targets=["not"], spelling_allowed=False, letters_passing=[])
    g["admitted_sha256"] = G.canonical_sha256(g["admitted"])
    g.update(kw)
    return g


def test_each_lever_follows_its_own_stored_verdict():
    out = X.levers_of(w5("v1"), w2b("E"), cons("candidate"), gate())
    assert out["base"] == "v1" and out["levers"] == ["F", "C", "V"] and out["finger"] == [5.0, 4] and out["stacked"] == "B+F+C+V"
    assert X.levers_of(w5("v1"), w2b("W"), cons("closed"), gate())["finger"] == [1.9, 1]
    assert X.levers_of(w5("v1"), w2b(None), cons("unresolved"), gate(void=True))["levers"] == []
    assert X.levers_of(w5("v1"), w2b("E", void=True), cons("candidate", void=True), gate())["levers"] == ["V"]
    assert X.levers_of(w5(None), w2b(None, base="official"), cons("candidate", base="official"), gate(void=True))["levers"] == ["C"]
    assert X.levers_of(w5("v2", void=True), w2b(None, base="official"), cons("closed", base="official"), gate())["base"] == "official"


@pytest.mark.parametrize("change,match", [
    (dict(w5=None), "not stored"), (dict(w2b=None), "waits for W2"), (dict(cons=None), "consensus re-read"), (dict(gate=None), "the gate"),
    (dict(w2b=w2b(base="official")), "not this base"), (dict(w2b=w2b(sha="0" * 64)), "declared verdict"),
    (dict(cons=cons(base="official")), "not this base"), (dict(cons=cons(declared="0" * 40)), "declared levers"),
    (dict(cons=cons(outcome="maybe")), "outcome"), (dict(w2b=w2b(adopted="Z")), "not one of its filters"),
    (dict(cons=cons(digest=None)), "code digest"), (dict(cons=cons(digest="xyz")), "code digest"),
    (dict(cons=cons(declared="9135931")), "declared levers"),
    (dict(gate=gate(smoke=True)), "full measurement"), (dict(gate=gate(admitted_sha256="0" * 64)), "own hash"),
    (dict(gate=gate(fresh_set=dict(sha256="0" * 64))), "another fresh set"),
])
def test_a_missing_or_foreign_verdict_refuses_the_plan(change, match):
    args = dict(w5=w5("v1"), w2b=w2b(), cons=cons(), gate=gate())
    args.update(change)
    with pytest.raises(SystemExit, match=match):
        X.levers_of(args["w5"], args["w2b"], args["cons"], args["gate"])


def test_forms_and_ablation_rows():
    assert X.forms_needed(["F", "C", "V"]) == ["B", "B+F", "B+V", "B+F+V"]
    assert X.forms_needed(["C"]) == ["B"] and X.forms_needed(["V"]) == ["B", "B+V"]
    assert X.ablation_rows(["F", "C", "V"]) == ["B+F", "B+C", "B+V", "B+F+C+V"] and X.ablation_rows(["V"]) == ["B+V"] and X.ablation_rows([]) == []
    assert X.composed_of(["C", "V"]) == "B+V" and X.composed_of(["C"]) == "B" and X.form_name(["V", "C", "F"]) == "B+F+C+V"
    assert X.consensus_forms(dict(levers=["F", "C"])) == ["B", "B+F"] and X.consensus_forms(dict(levers=["F"])) == []


# ---- synthetic draws and the verdict ---------------------------------------------------------------------------------------------

S = 16
TEXTS = [f"the {w} goes to the house and the dog runs fast" for w in ("cat", "man", "boy", "girl", "car", "bus", "red", "big",
                                                                      "old", "new", "hot", "sun", "sky", "sea", "day", "way")]
RECORDS = [dict(id=f"s{i}", text=t) for i, t in enumerate(TEXTS)]
R10 = {w: 1. for w in ("cat", "man", "boy", "house", "dog", "run", "fast", "go")}


def plan_for(levers=("V",), base="v1"):
    import w2b_finger_read as W2B
    levers = [x for x in X.LEVERS if x in levers]
    return dict(kind="stacked-read-plan", smoke=False, base=base, base_options=W2B.ARMS[base], finger=[5.0, 4] if "F" in levers else None,
                levers=levers, stacked=X.form_name(levers), forms=X.forms_needed(levers), ablation=X.ablation_rows(levers), sources={})


def draws(levers=("V",), delta=None, spot=None, spec=None, bleu_bad=(), wrist=None, base_wrist=1.2, blank_extra=None, seed=0):
    """{draw: shard} with every form the plan needs; ``delta`` etc. map a composed form to its effect against B."""
    delta, spot, spec, wrist, blank_extra = delta or {}, spot or {}, spec or {}, wrist or {}, blank_extra or {}
    rng = np.random.default_rng(seed)
    forms = plan_for(levers)["forms"]
    out = {}
    for k in X.DRAWS:
        rows = []
        dk = rng.normal() * .004
        for i, r in enumerate(RECORDS):
            fr = {}
            base_own = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            for f in forms:
                own = base_own + (0. if f == "B" else delta.get(f, 0.) + rng.normal() * .002)
                words = ["dog", "house"] + (["fast"] if f != "B" and "V" in f else [])
                fr[f] = dict(own=own, deranged=own - .1 - (0. if f == "B" else spec.get(f, 0.)), blank_own=.2 + blank_extra.get(f, 0.), tokens=10,
                             frames=100 + i, recall=.5 + (0. if f == "B" else spot.get(f, 0.)) + rng.normal() * .01, recall_mismatched=.1,
                             wrist={rate: {side: base_wrist * (1. if f == "B" else wrist.get(f, 1.)) for side in ("pooled", "left", "right")}
                                    for rate in ("raw", "3hz")},
                             hypothesis="zzz qqq" if f in bleu_bad else " ".join(r["text"].split()[:6]), words=words, groups=[None] * len(words),
                             empty=False, fit="fitted")
            rows.append(dict(id=r["id"], forms=fr))
        out[k] = dict(kind="stacked-read-draw", draw=k, smoke=False, rows=rows, forms=forms)
    return out


def controls(shards, plan, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, base=plan["base"], levers=plan["levers"]), **kw)
            for k in shards}


def consensus_files(levers, pick=lambda g, i: i % 8, **kw):
    forms = X.consensus_forms(dict(levers=list(levers)))
    return {g: dict(dict(draws=list(d), forms={f: dict(picks=[pick(g, i) for i in range(S)]) for f in forms}, code_digest=X.code_digest(),
                         rule_sha256=DECLARED), **kw) for g, d in X.GROUPS.items()}


def decide(mod=None, levers=("V",), boot=200, cons_pick=None, **kw):
    mod = mod or X
    plan = plan_for(levers)
    shards = draws(levers, **kw)
    files = consensus_files(levers, cons_pick or (lambda g, i: i % 8)) if "C" in levers else None
    opts = dict(contractions=True, digits=True) if "V" in levers else {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", S)
        return mod.verdict(plan, shards, controls(shards, plan), files, RECORDS, declared=DECLARED, r10=R10, options=opts, boot=boot)


def test_a_small_gain_is_adopted_non_inferior_and_a_large_one_superior():
    o = decide(delta={"B+V": -.005})                                # inside the margin, below 0: non-inferior, not superior
    assert not o["void"] and o["adopted"] == "B+V" and o["rc0_form"] == "B+V" and not o["primary"]["superior"]
    assert o["primary"]["units"] == "draws" and o["primary"]["likelihood_margin"]["draws"] == 32 and o["primary"]["likelihood_margin"]["bound"] == "two-way bootstrap"
    o = decide(delta={"B+V": .05})
    assert o["primary"]["superior"] and o["headline"]["superiority_claimed"] and "(superior)" in o["outcome"]
    o = decide(delta={"B+V": -.05})
    assert o["adopted"] is None and o["rc0_form"] == "v1" and not o["primary"]["checks"]["non_inferior"]


@pytest.mark.parametrize("kw,check", [
    (dict(spot={"B+V": -.06}), "spotting_guard"), (dict(spec={"B+V": -.05}), "sentence_specific"),
    (dict(bleu_bad=("B+V",)), "bleu_guard"), (dict(wrist={"B+V": 2.}), "wrist_floor"),
])
def test_each_guard_alone_blocks_adoption(kw, check):
    o = decide(delta={"B+V": .02}, **kw)
    assert o["primary"]["checks"][check] is False and o["adopted"] is None
    assert all(v for c, v in o["primary"]["checks"].items() if c != check)


def test_the_margin_is_over_each_forms_own_blank():
    o = decide(delta={"B+V": .0}, blank_extra={"B+V": .1})         # a longer stacked form whose blank reads higher: its margin falls
    assert o["primary"]["likelihood_margin"]["difference"] == pytest.approx(-.1, abs=.01) and o["adopted"] is None


def test_consensus_rows_are_paired_per_group_against_the_groups_mean_draw():
    o = decide(levers=("C", "V"), delta={"B+V": .01})
    assert o["primary"]["units"] == "groups" and o["primary"]["likelihood_margin"]["draws"] == 4
    lm = o["primary"]["likelihood_margin"]
    assert lm["lower_adjusted"] == min(lm["bootstrap_lower"], lm["t_lower"]) and lm["bound"].startswith("envelope")
    assert set(o["ablation"]) == {"B+C", "B+V"} and o["ablation"]["B+V"]["units"] == "draws" and o["ablation"]["B+C"]["report_only"]
    shards = draws(("C", "V"))
    m = X.values(shards, "B", "margin")
    picks = consensus_files(("C", "V"))
    U = X.unit_matrix(m, consensus=X.picks_of(picks, "B"))
    assert U.shape == (4, S) and U[1, 5] == m[X.GROUPS[2][5 % 8]][5]
    B = X.base_units(m, grouped=True)
    assert np.allclose(B[2], np.mean([m[k] for k in X.GROUPS[3]], 0))


def test_no_lever_gives_the_base_headline_and_no_comparison():
    plan = plan_for(())
    shards = draws(())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", S)
        o = X.verdict(plan, shards, controls(shards, plan), None, RECORDS, declared=DECLARED, r10=R10, options={}, boot=100)
    assert o["primary"] is None and o["adopted"] is None and "base" in o["headline"] and "no lever" in o["outcome"]


def test_void_reasons_and_refusals():
    plan = plan_for(("V",))
    shards = draws(("V",))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", S)
        run = lambda c, files=None, p=plan: X.verdict(p, shards, c, files, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50)  # noqa: E731
        c = controls(shards, plan)
        c[210]["reproduced"] = False
        assert run(c)["void"]
        c = controls(shards, plan, levers=["F"])
        assert run(c)["void"]
        for change in (lambda c: c[203].update(rule_sha256="b" * 64), lambda c: c[203].update(code_digest="c" * 64)):
            c = controls(shards, plan)
            change(c)
            with pytest.raises(SystemExit):
                run(c)
        c = controls(shards, plan)
        del c[224]
        with pytest.raises(SystemExit, match="not final"):
            run(c)
        shards[207]["rows"][3]["forms"]["B"]["blank_own"] += .01          # another environment
        assert any("blank" in r for r in run(controls(shards, plan))["void_reasons"])
        shards[207]["rows"][3]["forms"]["B"]["blank_own"] -= .01
        shards[208]["rows"][2]["forms"]["B"]["frames"] += 1
        assert any("predicted lengths" in r for r in run(controls(shards, plan))["void_reasons"])
        shards[208]["rows"][2]["forms"]["B"]["frames"] -= 1
        pc = plan_for(("C", "V"))
        sc = draws(("C", "V"))
        bad = consensus_files(("C", "V"))
        bad[2]["forms"]["B"]["picks"] = bad[2]["forms"]["B"]["picks"][:-1]
        o = X.verdict(pc, sc, controls(sc, pc), bad, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50)
        assert o["void"] and any("picks" in r for r in o["void_reasons"])
        o = X.verdict(pc, sc, controls(sc, pc), None, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50)
        assert o["void"]


def test_the_verdict_refuses_another_bootstrap(monkeypatch):
    monkeypatch.setattr(X, "check_declared", lambda sha: sha)
    with pytest.raises(SystemExit, match="bootstrap"):
        X.run_verdict(types.SimpleNamespace(store="dir:/nonexistent", prefix="D", declared_sha=DECLARED, output_file="/x/v.json", bootstrap=2000))


def test_the_wrist_floor():
    import w5_variant_verdict as V
    inside = {r: {s: (lo + hi) / 2 for s, (lo, hi) in V.SPAN[r].items()} for r in V.SPAN}
    out = {r: {s: hi + .3 for s, (lo, hi) in V.SPAN[r].items()} for r in V.SPAN}
    further = {r: {s: hi + .5 for s, (lo, hi) in V.SPAN[r].items()} for r in V.SPAN}
    closer = {r: {s: hi + .1 for s, (lo, hi) in V.SPAN[r].items()} for r in V.SPAN}
    assert X.wrist_floor(inside, inside)["passes"] and not X.wrist_floor(inside, closer)["passes"]
    assert X.wrist_floor(out, closer)["passes"] and X.wrist_floor(out, out)["passes"] and not X.wrist_floor(out, further)["passes"]


def test_the_coverage_read_is_text_only_and_never_negative_by_construction():
    c = X.coverage_read(["I can't go home.", "The dog's house"], {"go": 1., "home": 1., "not": 1., "can": 1., "dog": 1., "house": 1.},
                        dict(contractions=True, digits=True), boot=200)
    assert c["stacked"] >= c["base"] and c["difference"] >= 0 and c["ci95"][0] <= c["difference"] <= c["ci95"][1]


# ---- consensus -------------------------------------------------------------------------------------------------------------------

def test_consensus_picks_the_draw_nearest_the_others_on_global_medians():
    D = 8
    pts = np.zeros((3, D))
    pts[0] = [0, 1, 1.2, 5, 6, 7, 8, 9]
    pts[1] = [3, 3.1, 0, 3, 3.2, 9, 3, 3]
    pts[2] = [1, 1, 1, 1, 1, 1, 1, 1]
    pair = np.abs(pts[:, :, None] - pts[:, None, :])
    for i in range(3):
        np.fill_diagonal(pair[i], np.nan)
    out = X.consensus_picks(pair, pair.copy())
    expect = [int(np.argmin(np.nanmean(pair[i], 1))) for i in range(3)]
    assert out["picks"] == expect and out["picks"][2] == 0                       # ties: the first
    iu = np.triu_indices(D, 1)
    assert out["body_median"] == pytest.approx(float(np.nanmedian(pair[:, iu[0], iu[1]])))


def test_group_distances_read_frame_aligned_points(tmp_path):
    from rc_translate import CONSENSUS_BODY, CONSENSUS_HANDS
    P = max(CONSENSUS_BODY + CONSENSUS_HANDS) + 1
    rng = np.random.default_rng(0)
    paths = []
    for d in range(3):
        pts = [rng.normal(size=(5 + i, P, 2)).astype(np.float32) for i in range(4)]
        np.savez(tmp_path / f"d{d}.npz", points=np.concatenate(pts), valid=np.ones((sum(map(len, pts)), P), bool),
                 offsets=np.cumsum([0] + [len(p) for p in pts]))
        paths.append(tmp_path / f"d{d}.npz")
    pb, ph = X.group_distances(paths)
    assert pb.shape == (4, 3, 3) and np.isnan(pb[0, 1, 1]) and pb[2, 0, 1] == pb[2, 1, 0] and np.isfinite(ph[3, 0, 2])
    np.savez(tmp_path / "d9.npz", points=np.zeros((10, P, 2), np.float32), valid=np.ones((10, P), bool), offsets=np.array([0, 2, 4, 6, 10]))
    with pytest.raises(SystemExit, match="frame-aligned"):
        X.group_distances(paths[:2] + [tmp_path / "d9.npz"])
    pb2, _ = X.group_distances(paths[:2] + [tmp_path / "d9.npz"], resample=True)     # a capped base: draws resampled to the shortest
    assert pb2.shape == (4, 3, 3) and np.isfinite(pb2).sum() == 4 * 6


def test_resampled_points_keep_their_ends_and_validity():
    pts = np.arange(10, dtype=np.float32).reshape(5, 1, 2)
    val = np.array([[True], [True], [False], [True], [True]])
    p, v = X.resample_points(pts, val, 3)
    assert p.shape == (3, 1, 2) and np.allclose(p[0], pts[0]) and np.allclose(p[-1], pts[-1]) and v[:, 0].tolist() == [True, False, True]
    assert X.resample_points(pts, val, 5)[0] is pts


# ---- the per-draw control and the pod's reproduction check ----------------------------------------------------------------------

def control_shard(plan, levers=("V",)):
    shard = draws(levers)[201]
    shard.update(plan_sha256="P", set_sha256=X.SET_SHA, forms=plan["forms"],
                 cache=dict(draw=201, recipe=dict(checkpoint_key=X.G.W14B[0], generator_mix_sha256=X.G.R14B[1], recognizer_run="sign-recognizer-v3d",
                                                  samples=16, no_decoder_gains=None)))
    return shard


def test_the_control_checks_structure_only():
    plan = dict(plan_for(("V",)), _sha256="P")
    shard = control_shard(plan)
    assert X.control_rows(shard, plan, draw=201) == []
    assert X.control_rows(shard, plan, draw=202)                                    # another draw's cache
    bad = json.loads(json.dumps(shard))
    bad["rows"][0]["forms"]["B+V"]["words"] = ["house", "dog", "fast"]            # official words out of order
    assert any("in order" in m for m in X.control_rows(bad, plan, draw=201))
    bad = json.loads(json.dumps(shard))
    bad["rows"][1]["forms"]["B+V"]["frames"] += 3
    assert any("predicted length" in m for m in X.control_rows(bad, plan, draw=201))
    bad = json.loads(json.dumps(shard))
    bad["rows"][1]["forms"]["B+V"]["own"] = None
    assert any("likelihood" in m for m in X.control_rows(bad, plan, draw=201))
    bad = json.loads(json.dumps(shard))
    bad["cache"]["recipe"]["samples"] = 4
    assert X.control_rows(bad, plan, draw=201) and not X.control_rows(bad, plan, draw=201, smoke=True)
    assert X.is_subsequence(["a", "b"], ["x", "a", "y", "b"]) and not X.is_subsequence(["b", "a"], ["a", "b"])


def test_the_reproduction_check_compares_plan_motion_and_the_blank_only():
    stored = dict(clips=[dict(sign="s1", plans={"core_crossfade": {"predicted": dict(frames=90, fit="fitted")}},
                              motion={"core_crossfade@predicted": dict(wrist_speed=1.5)}, likelihood={"blank@predicted": [-3., -3.1, 12]})])
    mine = [dict(sign="s1", plan=dict(frames=90, fit="fitted"), motion=dict(wrist_speed=1.5), blank=[-3.0005, -3.1, 12])]
    assert X.smoke_check_rows(mine, stored)["reproduced"]
    for change in (dict(plan=dict(frames=91, fit="fitted")), dict(motion=dict(wrist_speed=1.50001)), dict(blank=[-3.002, -3.1, 12]),
                   dict(blank=[-3., -3.1, 11]), dict(sign="s2")):
        assert not X.smoke_check_rows([dict(mine[0], **change)], stored)["reproduced"], change
    assert not X.smoke_check_rows([], stored)["reproduced"]


# ---- first read stands, uploads ----------------------------------------------------------------------------------------------------

def store_at(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    return DirectoryStore(tmp_path / "s")


def test_preflight_keeps_first_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    digest = "d" * 64
    store = store_at(tmp_path)
    store.put("D/caches/draw201/index.json", b"{}")
    store.put("D/draws/draw201/control.json", json.dumps(dict(code_digest=digest, environment=PLACE)).encode())
    assert X.check_rerun(store, "D", 0, digest, PLACE, None, tmp_path / "o") == [k for k in X.PODS[0] if k != 201]
    store.put("D/partial/20261222T010000Zp0/draw205/run-draw205.json", b"{}")
    with pytest.raises(SystemExit, match="first read stands"):
        X.check_rerun(store, "D", 0, digest, PLACE, "cause", tmp_path / "o")
    assert 205 not in X.check_rerun(store, "D", 0, digest, PLACE, "cause", tmp_path / "o2", recover=("partial/20261222T010000Zp0/draw205",))
    with pytest.raises(SystemExit, match="other code"):
        X.check_rerun(store, "D", 0, "e" * 64, PLACE, "cause", tmp_path / "o3", recover=("partial/20261222T010000Zp0/draw205",))
    store.put("D/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="stands outside"):
        X.check_rerun(store, "D", 0, digest, PLACE, "cause", tmp_path / "o4")


def test_a_void_stops_every_pod_and_any_rerun(tmp_path, monkeypatch):
    store = store_at(tmp_path)
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    assert X.run_others(types.SimpleNamespace(store="x", prefix="D", run="20261222T010000Zp1")) == 0
    store.put("D/void/draw203-x.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        X.run_others(types.SimpleNamespace(store="x", prefix="D", run="20261222T010000Zp1"))
    with pytest.raises(SystemExit, match="voided"):
        X.check_rerun(store, "D", 2, "d" * 64, PLACE, "c", tmp_path / "o")


def test_uploads_commit_each_draw_with_its_control_last_and_the_verdict_last():
    rels = ["draw201/control.json", "draw201/run-draw201.json", "draw201/points-B.npz", "draw201/recovered-from.json", "verdict.json", "group1.json"]
    assert sorted(rels, key=X.upload_rank) == ["draw201/recovered-from.json", "draw201/points-B.npz", "draw201/run-draw201.json",
                                               "draw201/control.json", "group1.json", "verdict.json"]


def test_last_modified_reads_the_r2_client_as_a_property():
    class Client:
        def head_object(self, Bucket, Key):
            from datetime import datetime, timezone
            return dict(LastModified=datetime(2026, 12, 22, 1, 2, 3, tzinfo=timezone.utc))
    store = types.SimpleNamespace(s3=Client(), bucket="b")
    assert X.last_modified(store, "k") == "2026-12-22T01:02:03Z"


# ---- mutants of the decision and gating code: each must break the battery -------------------------------------------------------

MUTANTS = [
    ('    checks = dict(non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN),', '    checks = dict(non_inferior=bool(lik["difference"] > -NI_MARGIN),'),
    ('bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),', 'bleu_guard=True,'),
    ('                  spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR),', '                  spotting_guard=bool(spot["ci95"][1] > SPOT_FLOOR),'),
    ('sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN),', 'sentence_specific=True,'),
    ('                  wrist_floor=wrist["passes"])', '                  wrist_floor=True)'),
    ('                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.),', '                superior=bool(all(checks.values()) and lik["difference"] > 0.),'),
    ('    adopted = plan["stacked"] if stacked["passes"] else None', '    adopted = plan["stacked"] if stacked["checks"]["non_inferior"] else None'),
    ('                v = None if x.get("own") is None or x.get("blank_own") is None else x["own"] - x["blank_own"]',
     '                v = None if x.get("own") is None or x.get("blank_own") is None else x["own"]'),
    ('                v = None if x.get("own") is None or x.get("deranged") is None else x["own"] - x["deranged"]',
     '                v = None if x.get("own") is None or x.get("deranged") is None else x["own"]'),
    ('    return np.stack([np.nanmean(np.stack([per_draw[k] for k in draws]), 0) for draws in GROUPS.values()])',
     '    return np.stack([per_draw[draws[0]] for draws in GROUPS.values()])'),
    ('        rows.append(np.array([per_draw[draws[p]][i] for i, p in enumerate(picks)], float))',
     '        rows.append(np.array([per_draw[draws[0]][i] for i, p in enumerate(picks)], float))'),
    ('        picks.append(int(np.nanargmin(mean)) if np.isfinite(mean).any() else 0)', '        picks.append(int(np.nanargmax(mean)) if np.isfinite(mean).any() else 0)'),
    ('        ok = all(span_distance(arm[r][s], V.SPAN[r][s]) == 0. for r in V.SPAN for s in V.SPAN[r])',
     '        ok = all(span_distance(arm[r][s], V.SPAN[r][s]) <= .5 for r in V.SPAN for s in V.SPAN[r])'),
    ('        if c.get("reproduced") is not True:\n            wrong.append', '        if False:\n            wrong.append'),
    ('            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for a, b in zip(blank, first_blank)):',
     '            if any(abs(a - b) > 10 * LIKELIHOOD_TOLERANCE for a, b in zip(blank, first_blank)):'),
    ('    if other_rule:\n        raise SystemExit', '    if False:\n        raise SystemExit'),
    ('    if present and digests != {code_digest()}:', '    if False:'),
    ('    if w2b.get("void"):\n        return None', '    if False:\n        return None'),
    ('    return outcome == "candidate"', '    return outcome != "closed"'),
    ('    return not gate.get("void")', '    return True'),
    ('    if w2b.get("base_arm") != base:', '    if False:'),
    ('    if verdict.get("decision_arm") != base:', '    if False:'),
    ('    if verdict is None:\n        raise SystemExit', '    if verdict is None:\n        return False\n        raise SystemExit'),
    ('        if k in read_texts:', '        if False:'),
    ('                if not is_subsequence(base["words"], kept):', '                if False:'),
    ('    names = ["B"] + [form_name([x]) for x in composed] + ([form_name(composed)] if len(composed) > 1 else [])',
     '    names = ["B"] + [form_name([x]) for x in composed]'),
    ("        if a is None or b is None or a[2] != b[2] or not abs(float(a[0]) - float(b[0])) <= LIKELIHOOD_TOLERANCE:",
     "        if a is None or b is None or not abs(float(a[0]) - float(b[0])) <= 10 * LIKELIHOOD_TOLERANCE:"),
    # the review of 52b334a: B1 (consensus under the declared rule), B2 (the envelope), B3, B16, B22, B24, A2 (a voided gate)
    ('    if foreign:\n        raise SystemExit(f"{foreign[0]}: its consensus picks were written', '    if False:\n        raise SystemExit(f"{foreign[0]}: its consensus picks were written'),
    ('if f.get("code_digest") != digest or f.get("rule_sha256") != declared]', 'if f.get("code_digest") != digest]'),
    ('    if foreign:\n        raise SystemExit(f"{foreign[0].split', '    if False:\n        raise SystemExit(f"{foreign[0].split'),
    ('            if control.get("rule_sha256") != declared or control.get("code_digest") != code_digest():', '            if False:'),
    ('code_digest=code_digest(), rule_sha256=declared,', 'code_digest=code_digest(), rule_sha256=rule_sha256(),'),
    ('lower_adjusted=round(min(res["lower_adjusted"], t["lower_adjusted"]), 6),', 'lower_adjusted=res["lower_adjusted"],'),
    ('    grouped = "C" in row.split("+")\n\n    def mean_of', '    grouped = False\n\n    def mean_of'),
    ('    if not SHA256.match(str(verdict.get("code_digest") or "")):', '    if False:'),
    ('    if cover["difference"] < 0:', '    if False:'),
    ('resample="--core-squeeze-cap" in plan["base_options"])', 'resample=False)'),
    ('    lik = mean_of("margin", ALPHA)', '    lik = mean_of("margin", .05)'),
    ('    return dict(gate, void=True, void_markers=voids) if voids else gate', '    return gate'),
]


def refuses(fn, match: str = "") -> bool:
    try:
        fn()
    except SystemExit as error:
        return match in str(error)
    return False


def battery(mod) -> bool:
    """The decision and gating expectations, on a module built from (possibly mutated) source; True when every one holds."""
    try:
        o = mod_decide(mod, delta={"B+V": -.005})
        assert o["adopted"] == "B+V" and not o["primary"]["superior"]
        o = mod_decide(mod, delta={"B+V": .05})
        assert o["primary"]["superior"]
        alt = mod_decide(mod, delta={"B+V": -.03}, seed=3)
        assert alt["adopted"] is None
        for kw, check in ((dict(spot={"B+V": -.06}), "spotting_guard"), (dict(spec={"B+V": -.05}), "sentence_specific"),
                          (dict(bleu_bad=("B+V",)), "bleu_guard"), (dict(wrist={"B+V": 2.}), "wrist_floor")):
            o = mod_decide(mod, delta={"B+V": .02}, **kw)
            assert o["primary"]["checks"][check] is False and o["adopted"] is None, check
        assert mod_decide(mod, delta={"B+V": 0.}, blank_extra={"B+V": .1})["adopted"] is None
        # bounds, not points: draws alternate, so each mean sits on one side of its margin and its bound on the other
        o = alternating(mod, own=(.04, -.06))
        assert -.015 < o["primary"]["likelihood_margin"]["difference"] and o["primary"]["checks"]["non_inferior"] is False
        o = alternating(mod, own=(.05, -.03))
        assert o["primary"]["likelihood_margin"]["difference"] > 0 and o["primary"]["checks"]["non_inferior"] and not o["primary"]["superior"]
        o = alternating(mod, own=(.01, .01), recall=(.03, -.06))
        assert o["primary"]["spotting"]["difference"] > -.02 and o["primary"]["checks"]["spotting_guard"] is False
        o = mod_decide(mod, levers=("C", "V"), delta={"B+V": .01})
        assert o["primary"]["units"] == "groups"
        shards = draws(("C", "V"))
        m = mod.values(shards, "B", "margin")
        assert np.allclose(mod.base_units(m, grouped=True)[0], np.mean([m[k] for k in X.GROUPS[1]], 0))
        assert mod.unit_matrix(m, consensus={1: [3] * S, 2: [0] * S, 3: [0] * S, 4: [0] * S})[0, 4] == m[X.GROUPS[1][3]][4]
        pair = np.full((1, 8, 8), 4.)
        pair[0, 2, :] = pair[0, :, 2] = 1.
        np.fill_diagonal(pair[0], np.nan)
        assert mod.consensus_picks(pair, pair.copy())["picks"] == [2]
        import w5_variant_verdict as V
        inside = {r: {s: (lo + hi) / 2 for s, (lo, hi) in V.SPAN[r].items()} for r in V.SPAN}
        assert not mod.wrist_floor(inside, {r: {s: hi + .1 for s, (lo, hi) in V.SPAN[r].items()} for r in V.SPAN})["passes"]
        plan = plan_for(("V",))
        sh = draws(("V",))
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "SET_SENTENCES", S)
            c = controls(sh, plan)
            c[210]["reproduced"] = False
            assert mod.verdict(plan, sh, c, None, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50)["void"]
            sh2 = draws(("V",))
            sh2[207]["rows"][3]["forms"]["B"]["blank_own"] += .005
            assert mod.verdict(plan, sh2, controls(sh2, plan), None, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50)["void"]
            for change in (lambda c: c[203].update(rule_sha256="b" * 64), lambda c: c[203].update(code_digest="c" * 64)):
                c = controls(sh, plan)
                change(c)
                assert refuses(lambda: mod.verdict(plan, sh, c, None, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50))
        assert mod.levers_of(w5("v1"), w2b("E", void=True), cons("closed"), gate(void=True))["levers"] == []
        assert mod.levers_of(w5("v1"), w2b(None), cons("unresolved"), gate())["levers"] == ["V"]
        for args in ((w5("v1"), w2b(base="official"), cons(), gate()), (w5("v1"), w2b(), cons(base="official"), gate()),
                     (w5("v1"), w2b(), None, gate())):
            assert refuses(lambda: mod.levers_of(*args))
        rows = [dict(id=str(i), sentence=t, domain="d") for i, t in ((1, "Read."), (2, "Fresh."))]
        from round20_lib import text_key
        assert [r["id"] for r in mod.eligible_sentences(rows, {text_key("Read.")}, set())[0]] == ["2"]
        cp = dict(plan_for(("V",)), _sha256="P")
        bad = control_shard(cp)
        bad["rows"][0]["forms"]["B+V"]["words"] = ["house", "dog", "fast"]
        assert mod.control_rows(bad, cp, draw=201)
        assert mod.forms_needed(["F", "V"]) == ["B", "B+F", "B+V", "B+F+V"]
        stored = dict(clips=[dict(sign="s1", plans={"core_crossfade": {"predicted": dict(frames=90)}}, motion={"core_crossfade@predicted": {}},
                                  likelihood={"blank@predicted": [-3., 0., 12]})])
        assert not mod.smoke_check_rows([dict(sign="s1", plan=dict(frames=90), motion={}, blank=[-3.005, 0., 12])], stored)["reproduced"]
        assert not mod.smoke_check_rows([dict(sign="s1", plan=dict(frames=90), motion={}, blank=[-3., 0., 11])], stored)["reproduced"]
        assert review_battery(mod)
        return True
    except (AssertionError, SystemExit, KeyError, IndexError, TypeError, ValueError):
        return False


def alternating(mod, *, own, recall=(0., 0.), boot=400):
    """B+V against B with odd and even draws shifted apart (``own``, ``recall``: (odd, even) shifts)."""
    plan = plan_for(("V",))
    shards = draws(("V",))
    for j, k in enumerate(X.DRAWS):
        for r in shards[k]["rows"]:
            r["forms"]["B+V"]["own"] = r["forms"]["B"]["own"] + own[j % 2]
            r["forms"]["B+V"]["deranged"] = r["forms"]["B+V"]["own"] - .1
            r["forms"]["B+V"]["recall"] = r["forms"]["B"]["recall"] + recall[j % 2]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", S)
        return mod.verdict(plan, shards, controls(shards, plan), None, RECORDS, declared=DECLARED, r10=R10, options={}, boot=boot)


def review_battery(mod) -> bool:
    """The expectations of the review of 52b334a (B1, B2, B3, B16, B22, B24, a voided gate), on ``mod``."""
    import tempfile
    import vocab_gate as G
    import w5_variant_verdict as V
    pc, sc = plan_for(("C", "V")), draws(("C", "V"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", S)
        for kw in (dict(code_digest="e" * 64), dict(rule_sha256="b" * 64)):
            files = consensus_files(("C", "V"))
            files[2].update(kw)
            assert refuses(lambda: mod.verdict(pc, sc, controls(sc, pc), files, RECORDS, declared=DECLARED, r10=R10, options={}, boot=40))
        o = mod.verdict(pc, sc, controls(sc, pc), consensus_files(("C", "V")), RECORDS, declared=DECLARED, r10=R10, options={}, boot=80)
        lm = o["primary"]["likelihood_margin"]
        assert o["primary"]["units"] == "groups" and lm["lower_adjusted"] == min(lm["bootstrap_lower"], lm["t_lower"])
        mp.setattr(mod, "coverage_read", lambda *a, **k: dict(difference=-.01))
        assert mod.verdict(plan_for(("V",)), draws(("V",)), controls(draws(("V",)), plan_for(("V",))), None, RECORDS, declared=DECLARED, r10=R10,
                           options={}, boot=40)["void"]
    seen = []
    real = V.twoway_mean
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(V, "twoway_mean", lambda D, *, boot, level, seed=0: (seen.append(level), real(D, boot=boot, level=level, seed=seed))[1])
        mod_decide(mod, delta={"B+V": .02}, boot=40)
    assert seen[:4] == [.025] * 4                       # the base's level, then the primary, the specific margin, spotting
    D = np.array([[.03], [-.03], [.03], [-.03]]) * np.ones((4, 30))       # group effects only: the t bound lies below the bootstrap's
    res = V.twoway_mean(D, boot=400, level=.025)
    assert mod.decision_bound(res, res["per_draw"], grouped=True, level=.025)["lower_adjusted"] < res["lower_adjusted"]
    assert refuses(lambda: mod.consensus_lever(cons(digest=None), "v1"))
    with tempfile.TemporaryDirectory() as t, pytest.MonkeyPatch.context() as mp:
        t = Path(t)
        out = run_consensus_on(t / "a", mp, consensus_store(t / "a", lengths=[6, 7, 6, 9, 6, 6, 8, 6]), capped=True, mod=mod)
        assert out["rule_sha256"] == DECLARED
        assert refuses(lambda: run_consensus_on(t / "b", mp, consensus_store(t / "b", rule="b" * 64), mod=mod))
        store = store_at(t / "c")
        store.put("D/consensus/group1.json", json.dumps(dict(code_digest="d" * 64, rule_sha256="b" * 64)).encode())
        mp.setattr(mod, "rule_sha256", lambda: "r" * 64)
        assert refuses(lambda: mod.check_rerun(store, "D", 0, "d" * 64, PLACE, None, t / "o", declared=DECLARED))
        store.put(G.GATE_KEY, json.dumps(dict(kind=G.PROBE)).encode())
        store.put(f"{G.PREFIX}/void/gate-x.json", b"{}")
        assert mod.load_gate(store)["void"] is True
    return True


def mod_decide(mod, levers=("V",), boot=200, **kw):
    return decide(mod=mod, levers=levers, boot=boot, **kw)


def module_from(source: str):
    mod = types.ModuleType("stacked_read_mutant")
    mod.__file__ = str(ROOT / "scripts/stacked_read.py")
    exec(compile(source, "stacked_read_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))


# ---- the job and the word cache option --------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_order():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ('EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}', "smoke-check --output-file", 'cache 199 "$D/smoke/cache-$RUN"', '--void-prefix "$D/void"',
                   'STK_CACHE_ONLY', 'run plan --output-file "$W/plan.json"', 'run start --prefix "$D" --run "$RUN"', 'run others --prefix "$D"',
                   '"$D/partial/$RUN"', 'CACHE_TIMEOUT=${CACHE_TIMEOUT:-21600}', 'RUN_TIMEOUT=${RUN_TIMEOUT:-7200}', '--store-key "$D/inputs/entries.json"',
                   'STACKED-READ-DONE', '> "$W/quiet/$name.log" 2>&1', 'consensus --group "$g" --declared-sha "$STK_DECLARED"', 'for g in 1 2 3 4; do',
                   'BUDGET_SECONDS=${BUDGET_SECONDS:-172800}'):
        assert needle in job, needle
    smoke = job.index("smoke-check --output-file")
    declared = job.index('[ -n "${STK_DECLARED:-}" ] || { alert "STK_DECLARED is not set: no declared read')
    assert smoke < declared < job.index("run preflight") < job.index('run plan --output-file "$W/plan.json"') < job.index("run start")
    assert job.index("STK_CACHE_ONLY:-0") < job.index('run plan --output-file "$W/plan.json"')       # caches never wait for a verdict
    assert job.index('upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k"') > job.index('read_draw "$k"')


def test_the_word_cache_lists_entries_only_for_the_stacked_draws(tmp_path):
    import round20_word_cache as WC
    entries = tmp_path / "e.json"
    entries.write_text(json.dumps(dict(entries={"dog": 1.2, "a": 1.9})))
    sha = hashlib.sha256(entries.read_bytes()).hexdigest()
    args = types.SimpleNamespace(entries_file=str(entries), entries_sha256=sha, mix_key="M", mix_sha256="S")
    got = WC.select_entries(args, None)
    assert got[0] == ["a", "dog"] and got[1] == {"dog": 1.2, "a": 1.9} and got[4] == dict(entries_file=sha, count=2)
    args.entries_sha256 = "0" * 64
    with pytest.raises(SystemExit, match="does not match"):
        WC.select_entries(args, None)
    for argv in (["--draw", "33"], ["--sentences-key", "k", "--sentences-sha256", "s"]):
        with pytest.raises(SystemExit):
            WC.main(["run", "--store", f"dir:{tmp_path}", "--prefix", "P", "--checkpoint-key", "c", "--entries-file", str(entries),
                     "--entries-sha256", sha] + argv)


def test_the_blank_is_the_templates_first_frame_held_with_every_channel_invalid():
    from evaluate_text_to_motion import blanked
    from tests.test_generation_signing_space import signer_state
    template = blanked([signer_state(1, frames=9)])[0]
    b = X.blank_of(template, 30)
    assert len(b.timestamps) == 30 and all(not c.valid.any() for c in b.channels.values())
    assert set(b.channels) == set(template.channels)


# ---- B1: consensus under the declared rule only --------------------------------------------------------------------------------

def consensus_store(tmp_path, *, lengths=None, rule=DECLARED, digest=None):
    """A directory store holding group 1's eight final draws with B's points (``lengths``: frames per draw of sentence 0)."""
    from rc_translate import CONSENSUS_BODY, CONSENSUS_HANDS
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = store_at(tmp_path)
    P = max(CONSENSUS_BODY + CONSENSUS_HANDS) + 1
    rng = np.random.default_rng(0)
    for j, k in enumerate(X.GROUPS[1]):
        n0 = (lengths or [6] * 8)[j]
        pts = [rng.normal(size=(n0, P, 2)).astype(np.float32), rng.normal(size=(5, P, 2)).astype(np.float32)]
        path = tmp_path / f"p{k}.npz"
        np.savez(path, points=np.concatenate(pts), valid=np.ones((n0 + 5, P), bool), offsets=np.array([0, n0, n0 + 5]))
        data = path.read_bytes()
        store.put(f"D/draws/draw{k}/points-B.npz", data)
        store.put(f"D/draws/draw{k}/run-draw{k}.json", json.dumps(dict(points={"B": hashlib.sha256(data).hexdigest()})).encode())
        store.put(f"D/draws/draw{k}/control.json", json.dumps(dict(reproduced=True, rule_sha256=rule, code_digest=digest or X.code_digest())).encode())
    return store


def run_consensus_on(tmp_path, monkeypatch, store, *, capped=False, declared=DECLARED, mod=X):
    import w2b_finger_read as W2B
    monkeypatch.setattr(mod, "check_declared", lambda sha: sha)
    monkeypatch.setattr(mod, "open_store", lambda spec: store)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(levers=["C"], base_options=W2B.ARMS["v2" if capped else "v1"])))
    out = tmp_path / f"group1-{capped}.json"
    mod.run_consensus(types.SimpleNamespace(store="x", declared_sha=declared, prefix="D", plan=str(plan), group=1, work_dir=str(tmp_path / "w"),
                                            output_file=str(out)))
    return json.loads(out.read_bytes())


def test_consensus_runs_only_under_the_declared_rule_and_records_it(tmp_path, monkeypatch):
    store = consensus_store(tmp_path)
    out = run_consensus_on(tmp_path, monkeypatch, store)
    assert out["rule_sha256"] == DECLARED and out["code_digest"] == X.code_digest() and len(out["forms"]["B"]["picks"]) == 2
    with pytest.raises(SystemExit, match="another rule"):
        run_consensus_on(tmp_path / "b", monkeypatch, consensus_store(tmp_path / "b", rule="b" * 64))
    with pytest.raises(SystemExit, match="other code"):
        run_consensus_on(tmp_path / "c", monkeypatch, consensus_store(tmp_path / "c", digest="e" * 64))
    monkeypatch.undo()
    with pytest.raises(SystemExit):                       # a SHA other than the committed rule's is refused before anything is read
        X.run_consensus(types.SimpleNamespace(store="x", declared_sha="0" * 64, prefix="D", plan="p",
                                              group=1, work_dir="w", output_file="o"))


def test_a_capped_base_resamples_the_draws_an_uncapped_one_refuses(tmp_path, monkeypatch):
    lengths = [6, 7, 6, 9, 6, 6, 8, 6]
    out = run_consensus_on(tmp_path, monkeypatch, consensus_store(tmp_path, lengths=lengths), capped=True)
    assert out["capped"] is True and len(out["forms"]["B"]["picks"]) == 2
    with pytest.raises(SystemExit, match="frame-aligned"):
        run_consensus_on(tmp_path / "u", monkeypatch, consensus_store(tmp_path / "u", lengths=lengths), capped=False)


def test_the_verdict_and_the_preflight_refuse_foreign_consensus_files(tmp_path, monkeypatch):
    pc = plan_for(("C", "V"))
    sc = draws(("C", "V"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "SET_SENTENCES", S)
        for kw in (dict(code_digest="e" * 64), dict(rule_sha256="b" * 64)):
            files = consensus_files(("C", "V"))
            files[3].update(kw)
            with pytest.raises(SystemExit, match="consensus picks"):
                X.verdict(pc, sc, controls(sc, pc), files, RECORDS, declared=DECLARED, r10=R10, options={}, boot=50)
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    store = store_at(tmp_path)
    store.put("D/consensus/group1.json", json.dumps(dict(code_digest="d" * 64, rule_sha256=DECLARED)).encode())
    assert X.check_rerun(store, "D", 0, "d" * 64, PLACE, None, tmp_path / "o", declared=DECLARED) == list(X.PODS[0])
    with pytest.raises(SystemExit, match="consensus"):
        X.check_rerun(store, "D", 0, "d" * 64, PLACE, None, tmp_path / "o2", declared="b" * 64)
    with pytest.raises(SystemExit, match="consensus"):
        X.check_rerun(store, "D", 0, "e" * 64, PLACE, None, tmp_path / "o3", declared=DECLARED)


# ---- B2: the grouped bound and its calibration -----------------------------------------------------------------------------------

def test_a_grouped_row_decides_on_the_envelope_of_the_bootstrap_and_a_t_interval():
    import w5_variant_verdict as V
    rng = np.random.default_rng(0)
    D = rng.normal(.01, .05, (4, 50)) + rng.normal(0, .02, (4, 1))
    res = V.twoway_mean(D, boot=500, level=.025)
    g = X.decision_bound(res, res["per_draw"], grouped=True, level=.025)
    t = V.t_interval(np.asarray(res["per_draw"]), .025)
    assert g["lower_adjusted"] == round(min(res["lower_adjusted"], t["lower_adjusted"]), 6) <= res["lower_adjusted"]
    assert g["ci95"][0] <= res["ci95"][0] and g["ci95"][1] >= res["ci95"][1]
    assert X.decision_bound(res, res["per_draw"], grouped=False, level=.025)["lower_adjusted"] == res["lower_adjusted"]


def test_the_simulated_calibration_runs_and_reports_every_bound():
    out = X.simulate_bounds(.27, 2.39, grouped=True, reps=40, boot=200)
    assert out["units"] == 4 and set(out) >= {"bootstrap", "t", "envelope"} and out["envelope"] <= min(out["bootstrap"], out["t"]) + 1e-12
    assert X.simulate_bounds(.41, 1.46, grouped=False, reps=10, boot=100)["units"] == 32


# ---- B16, B24 ---------------------------------------------------------------------------------------------------------------------

def test_a_negative_coverage_voids_the_verdict(monkeypatch):
    monkeypatch.setattr(X, "coverage_read", lambda *a, **k: dict(base=.5, stacked=.49, difference=-.01, ci95=[-.02, 0.]))
    o = decide(delta={"B+V": .02})
    assert o["void"] and "fewer content words" in o["void_reasons"][0] and o["adopted"] is None


def test_the_primary_and_every_guard_are_read_at_their_declared_levels(monkeypatch):
    import w5_variant_verdict as V
    seen = []
    real = V.twoway_mean
    monkeypatch.setattr(V, "twoway_mean", lambda D, *, boot, level, seed=0: (seen.append(level), real(D, boot=boot, level=level, seed=seed))[1])
    decide(delta={"B+V": .02}, boot=60)
    assert seen[:4] == [X.ALPHA, X.ALPHA, X.ALPHA, .025] and X.ALPHA == .025       # the base's level, margin, specific, spotting


# ---- a real R2Store on an in-memory client (s3 is a property) ----------------------------------------------------------------------

class _Body:
    def __init__(self, b):
        self.b = b

    def read(self):
        return self.b


class FakeS3:
    """boto's client surface R2Store uses: get, put, head (404 when missing), paginated list (two keys a page)."""

    def __init__(self):
        self.objects, self.calls = {}, []

    def _miss(self, op):
        from botocore.exceptions import ClientError
        return ClientError({"Error": {"Code": "NoSuchKey" if op == "GetObject" else "404", "Message": "x"}}, op)

    def get_object(self, Bucket, Key, **kw):
        self.calls.append(("get", Key))
        if Key not in self.objects:
            raise self._miss("GetObject")
        return {"Body": _Body(self.objects[Key][0])}

    def put_object(self, Bucket, Key, Body, **kw):
        from datetime import datetime, timezone
        self.calls.append(("put", Key))
        self.objects[Key] = (Body if isinstance(Body, bytes) else Body.read(), datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc))
        return {}

    def head_object(self, Bucket, Key, **kw):
        self.calls.append(("head", Key))
        if Key not in self.objects:
            raise self._miss("HeadObject")
        return {"ContentLength": len(self.objects[Key][0]), "LastModified": self.objects[Key][1]}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None, **kw):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + 2]
        out = {"Contents": [{"Key": k} for k in page], "IsTruncated": start + 2 < len(keys)}
        if out["IsTruncated"]:
            out["NextContinuationToken"] = str(start + 2)
        return out


def fake_r2():
    from signtranslator.data.text_motion_dataset import R2Store
    s = R2Store(dict(R2_ENDPOINT_URL="https://example.invalid", R2_BUCKET="b", AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="y"))
    s._client = FakeS3()
    return s


def test_plan_preflight_and_upload_through_a_real_r2store(tmp_path, monkeypatch):
    import vocab_gate as G
    store = fake_r2()
    assert not callable(type(store).__dict__["s3"]) or isinstance(type(store).__dict__["s3"], property)
    for key, body in ((X.W5_VERDICT, w5("v1")), (X.W2B_VERDICT, w2b("E")), (X.CONSENSUS_VERDICT, cons("candidate")), (G.GATE_KEY, gate())):
        store.put(key, json.dumps(body).encode())
    plan = X.make_plan(store)
    assert plan["levers"] == ["F", "C", "V"] and plan["sources"]["w5"]["last_modified"] == "2026-12-21T12:00:00Z"
    assert all(v["last_modified"] == "2026-12-21T12:00:00Z" for v in plan["sources"].values())
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    monkeypatch.setattr(X, "check_declared", lambda sha: sha)
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    from tok_probes import environment
    for k in ("D/caches/draw201/index.json", "D/inputs/entries.json", "D/consensus/group1.json"):
        store.put(k, json.dumps(dict(code_digest=X.code_digest(), rule_sha256=DECLARED)).encode())
    store.put("D/draws/draw201/control.json", json.dumps(dict(code_digest=X.code_digest(), environment=environment())).encode())
    ns = types.SimpleNamespace(store="x", declared_sha=DECLARED, prefix="D", pod=0, out_dir=str(tmp_path / "o"), todo_file=str(tmp_path / "todo"),
                               rerun_cause=None, abandoned_run=None, recover=None)
    assert X.run_preflight(ns) == 0 and (tmp_path / "todo").read_text() == " ".join(str(k) for k in X.PODS[0] if k != 201)
    d = tmp_path / "up" / "draw205"
    d.mkdir(parents=True)
    for name in ("control.json", "run-draw205.json", "points-B.npz"):
        (d / name).write_bytes(b"{}")
    calls = len(store.s3.calls)
    assert X.run_upload(types.SimpleNamespace(store="x", out_dir=str(tmp_path / "up"), prefix="D/draws", partial=False, resume=False)) == 0
    puts = [k for op, k in store.s3.calls[calls:] if op == "put"]
    assert puts == ["D/draws/draw205/points-B.npz", "D/draws/draw205/run-draw205.json", "D/draws/draw205/control.json"]
    with pytest.raises(SystemExit, match="write-once"):
        X.run_upload(types.SimpleNamespace(store="x", out_dir=str(tmp_path / "up"), prefix="D/draws", partial=False, resume=False))
    store.put("D/void/draw209-x.json", b"{}")
    with pytest.raises(SystemExit, match="voided"):
        X.run_preflight(types.SimpleNamespace(**dict(vars(ns), out_dir=str(tmp_path / "o2"))))


def test_the_consensus_verdict_must_come_from_the_reviewed_script():
    assert X.SHA256.match(X.CONSENSUS_REVIEWED_DIGEST)
    assert X.consensus_lever(cons(), "v1") is True
    with pytest.raises(SystemExit, match="reviewed levers-2/3 script"):
        X.consensus_lever(cons(digest="c" * 64), "v1")
