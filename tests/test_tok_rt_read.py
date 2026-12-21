"""Tokenizer round-trip read: the rule gate, the pinned sign of every likelihood difference, the declared arithmetic (paired
clip bootstrap, two-way bootstrap and t over draws, their envelope), every gate of the outcome by mutation, the controls
(a miss voids), the build controls, the merge and verdict plumbing, and the job's guards. No R2, no GPU, no instrument: the
pod's smoke runs those."""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tok_rt_read as X  # noqa: E402

JOB = ROOT / "runpod/fleet/tok_rt_read.sh"


# ---- the declared rule ----------------------------------------------------------------------------------------------------------

def test_a_full_read_needs_the_declared_rule(tmp_path):
    rule = tmp_path / "rule.md"
    with pytest.raises(SystemExit, match="TOK_DECLARED"):
        X.check_declared(None, rule=rule)
    with pytest.raises(SystemExit, match="does not exist"):
        X.check_declared("0" * 64, rule=rule)
    rule.write_text("# rule - Draft\n")
    with pytest.raises(SystemExit, match="draft"):
        X.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest(), rule=rule)
    rule.write_text("# rule\nStatus: not yet declared.\n")
    with pytest.raises(SystemExit, match="not yet declared"):
        X.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest(), rule=rule)
    rule.write_text("# rule\n" + "x" * 4100 + "\nnot yet declared, draft\n")         # past the first 4,000 bytes: not read as the status
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha
    rule.write_text("# rule\n**Declared 2027-01-05 10:00 UTC**\n")
    with pytest.raises(SystemExit, match="not the declared"):
        X.check_declared("0" * 64, rule=rule)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha


DECLARED_LINE = r"^\**Declared \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC\b"


def rule_status(head: str) -> str:
    """'undeclared', 'declared', or 'mixed' (both or neither): the committed rule must state exactly one status in its first 4,000 bytes."""
    import re
    undeclared = head.startswith("# ") and "\nStatus: not yet declared." in head and "not yet declared" in head.lower()
    declared = re.search(DECLARED_LINE, head, re.M | re.I) is not None
    if undeclared and not declared:
        return "undeclared"
    if declared and "not yet declared" not in head.lower():
        return "declared"
    return "mixed"


def test_rule_status_reads_one_status_never_both():
    assert rule_status("# r\nStatus: not yet declared. The job refuses...\n") == "undeclared"
    assert rule_status("# r\n\n**Declared 2027-01-05 10:00 UTC** by the coordinator\n") == "declared"
    assert rule_status("# r\n\n**Declared 2027-01-05 10:00 UTC**\nStatus: not yet declared.\n") == "mixed"
    assert rule_status("# r\n\nDeclared 2027-01-05 10:00 UTC; the files say \"not yet declared\" nowhere else\n") == "mixed"
    assert rule_status("# r\nnothing\n") == "mixed"


def test_the_committed_rule_states_one_status_and_its_figures():
    """Passes before and after the declaration: either the undeclared status line (and no clock time anywhere) or a 'Declared <time> UTC' line, never both."""
    import re
    raw = X.RULE.read_bytes()
    assert X.RULE == ROOT / "reports" / "tok_rt_rule.md"
    head = raw[:4000].decode(errors="ignore")
    assert "DRAFT" not in head.upper()
    status = rule_status(head)
    assert status in ("undeclared", "declared"), status
    sha = hashlib.sha256(raw).hexdigest()
    if status == "undeclared":
        assert not re.search(rb"\d{1,2}:\d{2}\s*UTC", raw)
        with pytest.raises(SystemExit, match="not yet declared"):
            X.check_declared(sha)
    else:
        assert X.check_declared(sha) == sha
    text = raw.decode()
    for figure in ("ΔO ≤ −0.020 nats", "ΔR ≤ −0.015 nats", "BLEU ≤ −0.30", "lower bound ≥ −0.010 nats", "lower bound ≥ −0.15", "C2 − C1 > 0.5 × ΔR", "q ≥ 0.5", "q ≤ 0.25", "t = 3.1824",
                   "2,000 resamples, seed 0", "fewer than 475 shared clips", "whole bootstrap interval lie inside that part's region", "nearly unreachable", "unrounded values",
                   "the first v1 read stands", "with or without a cause", "`recover --from partial/<UTC>`", "within 1e-4", "identical to 4 places",
                   "the stored first forms are the ones used", "`--rerun-cause`", "outside `smoke/`, `partial/`, `logs/`, `void/` and `started/`", "`partial/<UTC>/` only", "clock and marks",
                   "Declared non-gating ALERT", "4.5 to 5 h", "neutral decode path versus the round trip", "`rule_sha256`", "`scripts/w5/variant_motion.py`"):
        assert figure in text, figure


def test_the_gates_are_the_rules():
    assert X.GATES == dict(oracle_nats=-.020, mono_nats=-.015, oracle_bleu=-.30, closed_nats=-.010, closed_bleu=-.15, recon_share=.5, codebook_q=.5, autoencoder_q=.25)
    assert X.T_975_DF3 == pytest.approx(3.182446305284263)
    try:
        from scipy.stats import t
    except ImportError:
        return
    assert t.ppf(.975, 3) == pytest.approx(X.T_975_DF3, abs=1e-12)


# ---- pins ---------------------------------------------------------------------------------------------------------------------

def test_the_pins_are_full_hashes_of_the_stored_objects():
    hexes = [X.A10_REPORT[1], X.A10_SHARD[1], X.A4_REPORT[1], *(sha for _, sha in X.PATH_READ_FORMS.values()), *(sha for d in X.ORACLE_STORED.values() for sha in d.values())]
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in hexes)
    assert X.ORACLE_STORED["v1"].keys() == X.ORACLE_STORED["parent"].keys() == set(X.DRAWS) and set(X.ORACLE_STORED["mirror"]) == {1, 2, 3}
    assert X.oracle_stored_key("mirror", 2).endswith("round20/parent-controls/forms-mirror/form-d2_oracle.json")
    assert X.oracle_stored_key("parent", 4).endswith("round20/parent-controls/forms/form-d4_oracle.json")
    assert X.A10_SHARD == (X.VM.STORED, X.VM.STOREDSHA) and X.VM.CACHESHA.startswith("d316d544")
    assert X.PREDICTED == "core_crossfade@predicted" and X.BLANK_PREDICTED == "blank@predicted"
    assert X.PREFIX.endswith("round20/tok-rt-read")


def test_the_forms():
    assert len(X.FORMS) == len(set(X.FORMS)) == 38
    assert X.form_names("control") == list(X.CONTROL_FORMS) and X.form_names("new") == list(X.NEW_FORMS)
    assert set(X.CONTROL_FORMS) >= set(X.ANCHORS) | {"round_trip_monocular", "blank_predicted", "official_predicted", "d4_oracle_stored"}
    assert not set(X.CONTROL_FORMS) & set(X.NEW_FORMS)
    with pytest.raises(SystemExit, match="unknown"):
        X.form_names("nearest_monocular,other")
    assert X.split_oracle("d3_oracle_rt_nearest_true") == (3, "rt_nearest_true") and X.split_oracle("nearest_monocular") is None
    for name in ("blank_predicted", "official_predicted", "official_predicted_recon", "nearest_monocular_predicted", "d1_oracle_stored", "d2_oracle_noquant_predicted"):
        assert X.at_predicted_length(name), name
    for name in ("blank", "nearest_monocular", "round_trip_monocular", "d2_oracle_nearest_true", "real_two_view"):
        assert not X.at_predicted_length(name), name


def test_predicted_frames_are_a10s_blank_at_predicted_length():
    from signtranslator.generation.compositional import normalise
    for text in ("", "Hello", "one two three four five six seven eight nine ten"):
        seconds = max(-.083 + .3691 * len(normalise(text)), .5)
        assert X.predicted_frames([text]) == [max(1, int(round(seconds * 24)))]
    assert X.predicted_frames([""]) == [12]                    # the 0.5 s floor


# ---- the sign of every likelihood difference ----------------------------------------------------------------------------------

def read_of(nll, hyps=None, refs=None):
    n = len(nll)
    refs = refs or [f"w{i} x{i} y{i} z{i}" for i in range(n)]
    return dict(signs=[f"s{i}" for i in range(n)], references=refs, hypotheses=hyps or list(refs), nll=[[float(v), 9.] for v in nll])


def test_the_likelihood_difference_is_negative_when_the_first_form_is_less_likely():
    worse, better = read_of([5., 6.]), read_of([4., 4.5])
    assert X.likelihood_difference(worse, better).tolist() == [-1., -1.5]
    assert X.likelihood_difference(better, worse).tolist() == [1., 1.5]
    idx = np.random.default_rng(0).integers(0, 2, (50, 2))
    assert X.single_pair(worse, better, idx)["likelihood"]["point"] == -1.25
    assert X.level(better, worse)["likelihood_minus_blank"] == 1.25          # a margin over blank is positive when the form beats it


def test_single_pair_bleu_is_a_minus_b_with_a_paired_interval():
    refs = [f"a{i} b{i} c{i} d{i} e{i}" for i in range(20)]
    full = read_of([1.] * 20, hyps=refs, refs=refs)
    half = read_of([1.] * 20, hyps=[" ".join(r.split()[:3]) for r in refs], refs=refs)
    idx = np.random.default_rng(0).integers(0, 20, (200, 20))
    row = X.single_pair(half, full, idx)
    assert row["bleu"]["point"] < 0 and row["bleu"]["ci95"][1] < 0
    assert row["likelihood"]["point"] == 0. and row["likelihood"]["ci95"] == [0., 0.]


def test_draw_pair_point_t_and_two_way_bootstrap():
    rng = np.random.default_rng(4)
    n = 40
    base = rng.normal(5., .3, (4, n))
    shift = np.array([-.01, -.03, -.02, -.04])                           # per-draw losses: mean -0.025
    a = [read_of(base[k] - shift[k]) for k in range(4)]                  # a has higher NLL: less likely
    b = [read_of(base[k]) for k in range(4)]
    idx = np.random.default_rng(0).integers(0, n, (500, n))
    didx = np.random.default_rng(1).integers(0, 4, (500, 4))
    row = X.draw_pair(a, b, idx, didx)["likelihood"]
    assert row["point"] == pytest.approx(-.025) and row["per_draw"] == pytest.approx(list(shift))
    half = X.T_975_DF3 * np.std(shift, ddof=1) / 2
    assert row["t"] == pytest.approx([-.025 - half, -.025 + half], abs=1e-5)
    assert row["bootstrap"][0] >= -.04 - 1e-9 and row["bootstrap"][1] <= -.01 + 1e-9     # clip noise cancels in pairs; only draws vary
    assert row["bootstrap"][0] < -.03 and row["bootstrap"][1] > -.02                      # so its width is the draws' alone: the bootstrap resamples draws
    assert row["envelope"] == [min(row["t"][0], row["bootstrap"][0]), max(row["t"][1], row["bootstrap"][1])]


def test_draw_pair_bleu_point_is_the_mean_of_the_per_draw_differences():
    refs = [f"a{i} b{i} c{i} d{i} e{i} f{i}" for i in range(30)]
    full = read_of([1.] * 30, hyps=refs, refs=refs)
    cut = [read_of([1.] * 30, hyps=[" ".join(r.split()[:keep]) for r in refs], refs=refs) for keep in (6, 5, 3, 2)]
    idx = np.random.default_rng(0).integers(0, 30, (100, 30))
    didx = np.random.default_rng(1).integers(0, 4, (100, 4))
    row = X.draw_pair(cut, [full] * 4, idx, didx)["bleu"]
    per = [X.corpus_bleu(c["hypotheses"], refs) - X.corpus_bleu(refs, refs) for c in cut]
    assert row["per_draw"] == pytest.approx(per) and row["point"] == pytest.approx(float(np.mean(per)), abs=1e-12)
    pooled = X.corpus_bleu(sum((c["hypotheses"] for c in cut), []), refs * 4) - 100.
    assert abs(pooled - row["point"]) > 1.                                                # pooling the draws' statistics would give another figure


def test_the_t_interval_is_over_exactly_four_draws():
    assert X.t_interval([1., 1., 1., 1.]) == [1., 1.]
    with pytest.raises(SystemExit, match="4 draws"):
        X.t_interval([1., 2., 3.])


def test_envelope_needs_both_intervals():
    assert X.envelope([-.3, -.1], [-.2, .05]) == [-.3, .05]
    assert X.envelope([-.3, -.1], None) is None


def test_q_is_the_share_the_quantiser_holds():
    n = 30
    o2 = [read_of([5.] * n) for _ in range(4)]                       # the round trip
    o1 = [read_of([4.9] * n) for _ in range(4)]                      # no round trip: 0.1 nats likelier
    o3 = [read_of([4.97] * n) for _ in range(4)]                     # no quantiser: recovers 0.03 of the 0.1
    idx = np.random.default_rng(0).integers(0, n, (100, n))
    didx = np.random.default_rng(1).integers(0, 4, (100, 4))
    q = X.quantiser_share(o1, o2, o3, idx, didx)
    assert q["point"] == pytest.approx(.3) and q["bootstrap"] == pytest.approx([.3, .3])
    same = X.quantiser_share(o2, o2, o3, idx, didx)                    # no round-trip loss: q undefined, and so is its interval
    assert same["point"] is None and same["bootstrap"] is None
    assert X.named_part(same) == "not named: q or its interval is undefined"
    o1_some = [read_of([5.] * n) for _ in range(3)] + [read_of([4.9] * n)]           # the round trip costs nothing on draws 1-3: resamples of those alone divide by zero
    partly = X.quantiser_share(o1_some, o2, o3, idx, didx)
    assert partly["point"] == pytest.approx(.03 / (.1 / 4)) and partly["bootstrap"] is None              # 0.03 recovered of a 0.025 mean loss


# ---- the outcome: every gate, by mutation -----------------------------------------------------------------------------------

def lik(point, lo, hi, key="envelope"):
    return {"point": point, key: [lo, hi], "ci95": [lo, hi], "envelope": [lo, hi]}


def measures(delta_o=(-.030, -.045, -.015), delta_r=(-.020, -.030, -.010), bleu=(-.40, -.70, -.10), recon=-.002, q=.15):
    return dict(delta_o=dict(likelihood=lik(*delta_o), bleu=lik(*bleu)), delta_r=dict(likelihood=lik(*delta_r), bleu=lik(-.2, -.5, .1)),
                recon=dict(likelihood=lik(recon, recon - .001, recon + .001)), q=dict(point=q, bootstrap=[q - .1, q + .1]))


CANDIDATE = measures()
CLOSED = measures(delta_o=(-.002, -.008, .004), delta_r=(-.003, -.009, .003), bleu=(-.02, -.12, .08))


def test_a_candidate_needs_every_condition():
    out = X.outcome(dict(v1=CANDIDATE, parent=CANDIDATE))
    assert out["decision"] == "candidate" and all(out["gates"]["candidate"].values())
    assert out["part"] == "autoencoder (latent rate or decoder)" and "200-clip" in out["route"]


@pytest.mark.parametrize("gate, v1, parent", [
    ("oracle_likelihood", measures(delta_o=(-.019, -.03, -.01)), CANDIDATE),            # not lost enough
    ("oracle_likelihood", measures(delta_o=(-.030, -.05, 0.)), CANDIDATE),              # upper bound at zero: not below it
    ("mono_likelihood", measures(delta_r=(-.014, -.02, -.01)), CANDIDATE),
    ("mono_likelihood", measures(delta_r=(-.020, -.03, .001)), CANDIDATE),
    ("oracle_bleu", measures(bleu=(-.29, -.5, -.1)), CANDIDATE),
    ("oracle_bleu", measures(bleu=(-.40, -.7, .01)), CANDIDATE),
    ("parent_direction", CANDIDATE, measures(delta_o=(0., -.01, .01))),                # the parent at zero: no agreement
    ("parent_direction", CANDIDATE, measures(delta_o=(.01, 0., .02))),
    ("parent_direction", CANDIDATE, None),                                              # no parent read
    ("recon_at_most_half", measures(recon=-.010), CANDIDATE),                          # re-encoding loses half of ΔR (-0.020): not less
    ("recon_at_most_half", measures(recon=-.015), CANDIDATE),
])
def test_each_candidate_condition_alone_blocks_it(gate, v1, parent):
    verdicts = dict(v1=v1) if parent is None else dict(v1=v1, parent=parent)
    out = X.outcome(verdicts)
    assert out["decision"] == "unresolved" and out["part"] is None
    assert [g for g, ok in out["gates"]["candidate"].items() if not ok] == [gate]


def test_the_gates_read_unrounded_values():
    near = measures(delta_o=(-.0199996, -.03, -.001))                     # rounds to -0.02000 at 5 places, but is above -0.020
    assert not X.gates(near, CANDIDATE)["candidate"]["oracle_likelihood"]
    near = measures(delta_r=(-.020, -.03, -.0000004))                      # an upper bound that rounds to -0.00000 is still below zero
    assert X.gates(near, CANDIDATE)["candidate"]["mono_likelihood"]
    third = read_of([4., 4., 5.])
    out = X.single_pair(third, read_of([4., 4., 4.]), np.random.default_rng(0).integers(0, 3, (50, 3)))
    assert out["likelihood"]["point"] == -1 / 3                             # stored unrounded; only displays round
    assert X.rounded(dict(a=[-1 / 3, dict(b=2 / 3)], c="x"), 4) == dict(a=[-.3333, dict(b=.6667)], c="x")
    assert X.quantiles([1 / 3] * 5) == [1 / 3, 1 / 3] and X.quantiles([np.nan, np.inf]) is None
    assert X.t_interval([1 / 3, 1 / 3, 1 / 3, 1 / 3]) == [1 / 3, 1 / 3]


def test_stored_bleu_is_unrounded():
    refs = [f"a{i} b{i} c{i} d{i} e{i} f{i} g{i}" for i in range(7)]
    read = dict(references=refs, hypotheses=[" ".join(r.split()[:3 + i % 4]) for i, r in enumerate(refs)])
    value = X.stored_bleu(read)
    assert value == X.corpus_bleu(read["hypotheses"], refs) and value != round(value, 3)


def test_every_record_names_the_rule_and_the_oracle_memo_is_per_sentence():
    """run_read and build_oracle need R2 and an instrument (the pod's smoke runs them); their source is pinned here."""
    import inspect
    assert "rule_sha256=rule_sha256()" in inspect.getsource(X.run_read)
    assert "rule_sha256=rule_sha256()" in inspect.getsource(X.run_control).split("if not reads")[1].split("P.write_report_once")[0]
    loop = inspect.getsource(X.build_oracle).split("for n, (row, ref) in enumerate(zip(composed, refs)):")[1]
    assert loop.lstrip().startswith("memo.clear()")


def test_the_a10_control_gates_on_unrounded_figures():
    reads = synthetic_reads()
    a10 = a10_like(reads)
    a10["likelihood"]["per_form"][X.PREDICTED] = [v - .0010004 for v in a10["likelihood"]["per_form"][X.PREDICTED]]    # 0.0010004 nats off: over 0.001, under it at 6 places
    row = X.a10_row(reads["official_predicted"], a10, X.PREDICTED)
    assert row["misses"] == ["NLL"] and row["nll_mean_absolute_difference"] == pytest.approx(.0010004, abs=1e-9)


def test_the_candidate_thresholds_are_inclusive():
    edge = measures(delta_o=(-.020, -.03, -.001), delta_r=(-.015, -.02, -.001), bleu=(-.30, -.5, -.001), recon=-.0074)
    assert X.outcome(dict(v1=edge, parent=edge))["decision"] == "candidate"


def test_a_void_failed_or_alerted_parent_cannot_agree():
    for kw in (dict(void=["parent"]), dict(failed=["parent"])):
        out = X.outcome(dict(v1=CANDIDATE, parent=CANDIDATE), **kw)
        assert out["decision"] == "unresolved" and not out["gates"]["candidate"]["parent_direction"]
        assert out["beside"]["parent"] in ("void", "failed")


def test_the_mirror_moves_nothing():
    contrary = measures(delta_o=(.05, .04, .06))
    assert X.outcome(dict(v1=CANDIDATE, parent=CANDIDATE, mirror=contrary))["decision"] == "candidate"
    assert X.outcome(dict(v1=CLOSED, mirror=CANDIDATE))["decision"] == "closed"
    assert X.outcome(dict(v1=CANDIDATE, parent=CANDIDATE), void=["mirror"])["decision"] == "candidate"


def test_closed_needs_all_three_lower_bounds():
    out = X.outcome(dict(v1=CLOSED))
    assert out["decision"] == "closed" and all(out["gates"]["closed"].values())
    edge = measures(delta_o=(-.002, -.010, .004), delta_r=(-.003, -.010, .003), bleu=(-.02, -.15, .08))
    assert X.outcome(dict(v1=edge))["decision"] == "closed"                                            # at the bounds: inclusive
    for gate, m in (("oracle_likelihood", measures(delta_o=(-.002, -.0101, .004), delta_r=(-.003, -.009, .003), bleu=(-.02, -.12, .08))),
                    ("mono_likelihood", measures(delta_o=(-.002, -.008, .004), delta_r=(-.003, -.0101, .003), bleu=(-.02, -.12, .08))),
                    ("oracle_bleu", measures(delta_o=(-.002, -.008, .004), delta_r=(-.003, -.009, .003), bleu=(-.02, -.1501, .08)))):
        out = X.outcome(dict(v1=m))
        assert out["decision"] == "unresolved" and [g for g, ok in out["gates"]["closed"].items() if not ok] == [gate]


def test_candidate_and_closed_cannot_both_hold():
    assert not all(X.gates(CANDIDATE, CANDIDATE)["closed"].values())
    assert not all(X.gates(CLOSED, CLOSED)["candidate"].values())


def test_a_void_or_failed_v1_decides_nothing():
    assert X.outcome({})["decision"] is None
    assert X.outcome(dict(v1=CANDIDATE, parent=CANDIDATE), void=["v1"])["decision"] is None
    assert X.outcome(dict(v1=CANDIDATE, parent=CANDIDATE), failed=["v1"])["decision"] is None


CODEBOOK, AUTOENCODER, NOT_NAMED = "codebook or quantiser", "autoencoder (latent rate or decoder)", "not named: q's interval is not wholly inside one part's region"


@pytest.mark.parametrize("q, interval, part", [
    (.6, [.5, .8], CODEBOOK), (.9, [.55, 1.3], CODEBOOK), (.5, [.5, .5], CODEBOOK),       # wholly inside q >= 0.5, the bound inclusive
    (.6, [.49, .8], NOT_NAMED),                                                  # the point inside, the interval crossing 0.5
    (.1, [-.1, .25], AUTOENCODER), (0., [-.2, .2], AUTOENCODER), (.25, [.25, .25], AUTOENCODER),       # wholly inside q <= 0.25, the bound inclusive
    (.1, [-.1, .26], NOT_NAMED),
    (.3, [.28, .32], NOT_NAMED), (.5, [.2, .8], NOT_NAMED), (.25, [.2, .6], NOT_NAMED),
    (.45, [.5, .6], NOT_NAMED),                                                  # the point must lie in the region too
    (None, [.5, .6], "not named: q or its interval is undefined"), (.6, None, "not named: q or its interval is undefined")])
def test_the_part_named_by_q_needs_its_whole_interval(q, interval, part):
    assert X.named_part(dict(point=q, bootstrap=interval)) == part


# ---- controls: exact, and a miss voids --------------------------------------------------------------------------------------------

def synthetic_read(name, n=12, instrument="v1", declared=False, level=0., draw=0, hyps_keep=1.):
    rng = np.random.default_rng(0)                    # the same clip noise in every form: differences are exactly the levels'
    refs = [" ".join(f"w{j}x{i}" for j in range(8)) for i in range(n)]
    keep = max(0, int(round(8 * hyps_keep)))
    noise = rng.normal(scale=.01, size=n)
    nll = np.stack([5. - level + noise, 6. + noise, 6.2 + noise], 1)
    return dict(form=name, instrument_name=instrument, declared_read=declared, list=dict(list="smoke:c02-train"), code_digest="d" * 64, rule_sha256=X.rule_sha256(), environment=dict(gpu="x"),
                instrument=dict(sha256="f" * 64), signs=[f"s{i}" for i in range(n)], groups=["c01", "c03", "c05"] * (n // 3), references=refs,
                hypotheses=[" ".join(r.split()[:keep]) for r in refs], nll=nll.tolist(), frames=[50] * n, seconds_over_reference=[1.] * n, valid_frame_share=[1.] * n,
                part_validity={p: [1.] * n for p in X.R.PARTS})


LEVELS = dict(real_two_view=1., blank=0., real_monocular=.2, nearest_two_view=1.1, nearest_monocular=.3, still_two_view=.05, still_monocular=.04, round_trip_monocular=.28,
              blank_predicted=0., official_predicted=.4, official_predicted_recon=.39, nearest_monocular_predicted=.25, rt_nearest_monocular_predicted=.23,
              noquant_nearest_monocular_predicted=.235)


def synthetic_reads(n=12, instrument="v1", declared=False):
    reads = {}
    for name in X.FORMS:
        oracle = X.split_oracle(name)
        if oracle:
            k, kind = oracle
            level = dict(stored=.35, nearest_predicted=.4, rt_nearest_predicted=.37, noquant_predicted=.375, nearest_true=.45, rt_nearest_true=.40)[kind] + .01 * k     # true length loses 0.05, predicted 0.03
        else:
            level = LEVELS[name]
        reads[name] = synthetic_read(name, n, instrument, declared, level, hyps_keep=min(1., .3 + level / 1.2))
    return reads


def a10_like(reads):
    signs, refs = reads["official_predicted"]["signs"], reads["official_predicted"]["references"]
    return dict(signs=list(signs), references=list(refs),
                forms={X.PREDICTED: dict(hypotheses=list(reads["official_predicted"]["hypotheses"])), X.BLANK_PREDICTED: dict(hypotheses=list(reads["blank_predicted"]["hypotheses"]))},
                likelihood=dict(per_form={X.PREDICTED: [-r[0] for r in reads["official_predicted"]["nll"]], X.BLANK_PREDICTED: [-r[0] for r in reads["blank_predicted"]["nll"]]}))


def stored_extra(reads, instrument):
    out = {X.oracle_form(k, "stored"): json.loads(json.dumps(reads[X.oracle_form(k, "stored")])) for k in X.ORACLE_STORED[instrument]}
    if instrument == "v1":
        out["round_trip_monocular"] = dict(json.loads(json.dumps(reads["round_trip_monocular"])), nll=[r[:1] for r in reads["round_trip_monocular"]["nll"]])   # the path read stored one column
        out["a10"] = a10_like(reads)
    return out


@pytest.mark.parametrize("instrument", ["v1", "parent", "mirror"])
def test_the_added_controls_are_exact_and_every_miss_counts(instrument):
    reads = synthetic_reads(instrument=instrument)
    stored = stored_extra(reads, instrument)
    rows, misses = X.extra_rows(instrument, reads, stored)
    assert misses == []
    assert ("d4_oracle_stored" in rows) == (instrument != "mirror")
    for name in [n for n in stored if n != "a10"]:
        broken = json.loads(json.dumps(stored))
        broken[name]["hypotheses"] = ["x"] * 12
        assert any(m.startswith(name) for m in X.extra_rows(instrument, reads, broken)[1]), name
        broken = json.loads(json.dumps(stored))
        broken[name]["nll"] = [[v + .01 for v in row] for row in broken[name]["nll"]]
        assert any(m.startswith(name) and "NLL" in m for m in X.extra_rows(instrument, reads, broken)[1]), name
    if instrument == "v1":
        for form, mine in ((X.PREDICTED, "official_predicted"), (X.BLANK_PREDICTED, "blank_predicted")):
            broken = dict(stored, a10=json.loads(json.dumps(stored["a10"])))
            broken["a10"]["forms"][form]["hypotheses"] = ["x"] * 12
            assert any(m.startswith(f"{mine}~a10 hypotheses") for m in X.extra_rows(instrument, reads, broken)[1])
            broken["a10"] = json.loads(json.dumps(stored["a10"]))
            broken["a10"]["likelihood"]["per_form"][form] = [v - .01 for v in broken["a10"]["likelihood"]["per_form"][form]]
            assert any(m == f"{mine}~a10 NLL" for m in X.extra_rows(instrument, reads, broken)[1])


def test_a10_row_aligns_by_sign_and_refuses_other_clips():
    reads = synthetic_reads()
    a10 = a10_like(reads)
    order = list(range(12))[::-1]
    flipped = dict(a10, signs=[a10["signs"][i] for i in order], references=[a10["references"][i] for i in order],
                   forms={f: dict(hypotheses=[v["hypotheses"][i] for i in order]) for f, v in a10["forms"].items()},
                   likelihood=dict(per_form={f: [v[i] for i in order] for f, v in a10["likelihood"]["per_form"].items()}))
    assert X.a10_row(reads["official_predicted"], flipped, X.PREDICTED)["misses"] == []
    other = dict(a10, signs=a10["signs"][:-1] + ["zz"])
    assert X.a10_row(reads["official_predicted"], other, X.PREDICTED)["misses"] == ["other clips than a10's"]
    missing = json.loads(json.dumps(a10))
    missing["likelihood"]["per_form"][X.PREDICTED] = [None] * 12
    assert "NLL" in X.a10_row(reads["official_predicted"], missing, X.PREDICTED)["misses"]


def write_reads(out, reads):
    out.mkdir(parents=True, exist_ok=True)
    for name, read in reads.items():
        (out / f"form-{name}.json").write_text(json.dumps(read))


def test_a_control_miss_voids_the_instrument(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "store")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    reads = synthetic_reads(instrument="parent", declared=True)
    write_reads(tmp_path / "f", {n: reads[n] for n in X.CONTROL_FORMS})
    monkeypatch.setattr(X.W, "stored_for", lambda instrument, s: {})
    monkeypatch.setattr(X.W, "control_rows", lambda instrument, r, stored, canary, mirror: ({}, []))
    good = stored_extra(reads, "parent")
    monkeypatch.setattr(X, "extra_stored", lambda instrument, s: good)
    monkeypatch.setattr(X, "code_digest", lambda: "d" * 64)
    assert X.main(["control", "--instrument", "parent", "--out-dir", str(tmp_path / "f"), "--void-prefix", "v/void"]) == 0
    assert json.loads((tmp_path / "f" / "control.json").read_text())["reproduced"] is True
    write_reads(tmp_path / "g", {n: reads[n] for n in X.CONTROL_FORMS})
    bad = json.loads(json.dumps(good))
    bad["d2_oracle_stored"]["hypotheses"] = ["x"] * 12
    monkeypatch.setattr(X, "extra_stored", lambda instrument, s: bad)
    assert X.main(["control", "--instrument", "parent", "--out-dir", str(tmp_path / "g"), "--void-prefix", "v/void"]) == 3
    assert store.exists(f"v/void/parent-{'d' * 64}.json")
    assert json.loads((tmp_path / "g" / "control.json").read_text())["reproduced"] is False
    monkeypatch.setattr(X, "extra_stored", lambda instrument, s: good)
    monkeypatch.setattr(X.W, "control_rows", lambda instrument, r, stored, canary, mirror: ({}, ["real_two_view hypotheses"]))     # W3's anchors miss: void too
    write_reads(tmp_path / "h", {n: reads[n] for n in X.CONTROL_FORMS})
    assert X.main(["control", "--instrument", "parent", "--out-dir", str(tmp_path / "h"), "--void-prefix", "v/void"]) == 3


def test_no_new_form_without_a_passed_control(tmp_path):
    X.require_control(True, list(X.CONTROL_FORMS), tmp_path, "v1")
    X.require_control(False, ["d1_oracle_nearest_predicted"], tmp_path, "v1")
    with pytest.raises(SystemExit, match="no passed control"):
        X.require_control(True, ["d1_oracle_nearest_predicted"], tmp_path, "v1")


def test_preflight_refuses_after_any_void(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    X.check_voids(store, "v/void", "d" * 64)
    for name in ("mirror", "build-oracle-draw3", "build-official", "build-monocular"):
        store.put(f"v/void/{name}-{'d' * 64}.json", b"{}")
        with pytest.raises(SystemExit, match="void"):
            X.check_voids(store, "v/void", "d" * 64)
        (tmp_path / "v" / "void" / f"{name}-{'d' * 64}.json").unlink()


# ---- build controls ---------------------------------------------------------------------------------------------------------------

class FakeState:
    def __init__(self, frames):
        self.timestamps = np.arange(frames) / 24.


def stored_row(**over):
    row = dict(clip=0, sign="s0", text="a b c", frames=40, empty=False, composition_words=["a", "b"], state_key="k", state_sha256="h",
               words=[dict(word="a", sign="r1", corpus="wlasl-text-r6", lo=2, hi=9, reason="entry")], dropped=[dict(word="b", reason="added_entry")])
    return dict(row, **over)


def made_of(row, true_frames=50, **over):
    out = dict(rebuilt=FakeState(row["frames"]), words=[dict(w) for w in row["words"]], dropped=[dict(d) for d in row["dropped"]])
    for kind, (_, length) in X.ORACLE_KINDS.items():
        frames = row["frames"] if length == "predicted" else true_frames
        out[kind] = dict(state=FakeState(frames), frames=frames)
    return dict(out, **over)


def test_the_oracle_build_control_and_each_miss(monkeypatch):
    gap = dict(byte_identical=False, same_clock_and_marks=True, max_abs=.13)
    monkeypatch.setattr(X, "state_gap", lambda state, row, store: gap)
    row = stored_row()
    assert X.oracle_misses(row, made_of(row), None, 50) == ([], gap)           # the rebuilt values are reported, never a miss: d2's codes can flip between devices
    moved = dict(byte_identical=False, same_clock_and_marks=False, max_abs=None)
    monkeypatch.setattr(X, "state_gap", lambda state, row, store: moved)
    misses, got = X.oracle_misses(row, made_of(row), None, 50)                 # another clock, channels or marks: a build miss
    assert got == moved and len(misses) == 1 and "clock, channels or marks" in misses[0]
    monkeypatch.setattr(X, "state_gap", lambda state, row, store: gap)
    other_pick = made_of(row, words=[dict(row["words"][0], sign="r2")])
    other_cut = made_of(row, words=[dict(row["words"][0], hi=10)])
    other_corpus = made_of(row, words=[dict(row["words"][0], corpus="rit-text-r6")])
    other_drop = made_of(row, dropped=[])
    long_rt = made_of(row)
    long_rt["rt_nearest_predicted"] = dict(state=FakeState(41), frames=40)
    short_true = made_of(row)
    short_true["nearest_true"] = dict(state=FakeState(49), frames=50)
    empty_here = made_of(row, rebuilt=None)
    for made, word in ((other_pick, "picks"), (other_cut, "cuts"), (other_corpus, "picks"), (other_drop, "dropped"), (long_rt, "41 frames"), (short_true, "49 frames"), (empty_here, "empty here")):
        misses, _ = X.oracle_misses(row, made, None, 50)
        assert any(word in m for m in misses), word
    none = stored_row(empty=True, words=[], dropped=[], composition_words=[])
    assert X.oracle_misses(none, dict(made_of(none, rebuilt=None, words=[], dropped=[]), **{k: dict(state=None, frames=0) for k in X.ORACLE_KINDS}), None, 50) == ([], None)


def test_the_rebuild_tally_is_report_only_and_its_alert_does_not_gate():
    gaps = [dict(byte_identical=True, same_clock_and_marks=True, max_abs=0.), dict(byte_identical=False, same_clock_and_marks=True, max_abs=.13),
            dict(byte_identical=False, same_clock_and_marks=False, max_abs=None)]
    tally = X.rebuild_tally(gaps)
    assert tally == dict(non_empty=3, byte_identical=1, same_clock_and_marks=2, within_1e5=1, max_abs_median=.065, max_abs_max=.13)
    notes = X.rebuild_notes(tally)
    assert len(notes) == 1 and notes[0].startswith("1 of 3 non-empty clips") and "non-gating" in notes[0]
    assert X.rebuild_notes(X.rebuild_tally(gaps[:1])) == [] and X.rebuild_notes(X.rebuild_tally([])) == []


def test_state_gap_measures_the_rebuilt_state(monkeypatch):
    from tests.test_path_read import monocular_state
    from build_recon_states import state_bytes
    state = monocular_state(0, frames=12)
    _, sha = state_bytes(state)
    assert X.state_gap(state, dict(state_sha256=sha), None) == dict(byte_identical=True, same_clock_and_marks=True, max_abs=0.)
    from dataclasses import replace
    body = state.channels["body"]
    moved = replace(state, channels=dict(state.channels, body=replace(body, values=np.where(body.valid[..., None], body.values + .01, 0.).astype(body.values.dtype))))
    monkeypatch.setattr("evaluate_text_to_motion.load_state", lambda store, key, sha: state)
    gap = X.state_gap(moved, dict(state_sha256=sha, state_key="k"), None)
    assert gap["byte_identical"] is False and gap["same_clock_and_marks"] is True and gap["max_abs"] == pytest.approx(.01, abs=1e-6)
    shorter = X.at_frames(state, 10)
    assert X.state_gap(shorter, dict(state_sha256=sha, state_key="k"), None) == dict(byte_identical=False, same_clock_and_marks=False, max_abs=None)


def test_oracle_clip_shares_one_cut_and_one_plan_across_fills(monkeypatch):
    import round15_stage2 as r2
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(r2, "plan_words", lambda words, model, vocab: dict(weights=[1.] * len(words)))

    def material(job, clip, pools, *, loaded, load, rule, timing, fractions, margin, tighten, records):
        assert timing == X.PC.TIMING and margin == X.PC.CORE_MARGIN and tighten is False and rule is None
        segs = [dict(word=w, sign=r["sign"], corpus=r["corpus"], lo=1, hi=len(loaded[r["sign"]]) - 2, reason="entry") for w, r in zip(job["words"], records)]
        return dict(segments=segs, fill=loaded[records[0]["sign"]][0])
    monkeypatch.setattr(r2, "oracle_material", material)
    monkeypatch.setattr("signtranslator.generation.composition_v2.predicted_seconds", lambda duration, text: 40 / 24.)

    class Real:
        pools = {"a": [1], "c": [1]}

        def of(self, entry):
            return None if entry == "b" else (dict(sign=f"r-{entry}", corpus="wlasl-text-r6"), entry)
    ctx = SimpleNamespace(plan_model=None, vocab=None, fractions=None, model=None, duration=None, added=frozenset({"b"}))

    def clip_of(fill, record, state, entry):
        return [fill] * 20

    def render(material, job, seconds, sample_id):
        calls.append((material["fill"], round(seconds * 24), sample_id))
        return FakeState(int(round(seconds * 24)))
    row = stored_row(composition_words=["a", "b", "c"])
    made = X.oracle_clip(row, ctx, Real(), clip_of, 55, render)
    assert made["dropped"] == [dict(word="b", reason="added_entry")] and [w["word"] for w in made["words"]] == ["a", "c"]
    assert calls[0] == ("neutral", 40, "parent-controls-oracle:0")                    # the stored recipe's sample id: its bytes can match
    kinds = {sid.split(":")[0].replace(f"{X.PROBE}-", ""): (fill, frames) for fill, frames, sid in calls[1:]}
    assert kinds == dict(nearest_predicted=("nearest", 40), rt_nearest_predicted=("rt_nearest", 40), noquant_predicted=("noquant", 40), nearest_true=("nearest", 55), rt_nearest_true=("rt_nearest", 55))
    empty = X.oracle_clip(stored_row(composition_words=[]), ctx, Real(), clip_of, 55, render)
    assert empty["rebuilt"] is None and all(empty[k]["state"] is None for k in X.ORACLE_KINDS) and empty["nearest_true"]["frames"] == 55


def test_fills_and_the_monocular_forms(monkeypatch):
    seen = []
    monkeypatch.setattr(X.T, "cap_form", lambda name, state, tok: seen.append(name) or ("filled", state))
    monkeypatch.setattr(X.P, "decoded_form", lambda name, state, tok, fit: (name, state))
    assert X.fill_clip("nearest", "s", None) == ("filled", "s")
    assert X.fill_clip("rt_nearest", "s", None) == ("round_trip", ("filled", "s"))
    assert X.fill_clip("noquant", "s", None) == ("no_quant", ("filled", "s"))
    assert seen == ["v0_nearest_fill"] * 3
    with pytest.raises(SystemExit, match="unknown fill"):
        X.fill_clip("neutral", "s", None)
    from tests.test_path_read import monocular_state
    r1 = monocular_state(0, frames=30)
    made = X.monocular_forms(r1, 47, None)
    r3 = made["nearest_monocular_predicted"]
    assert len(r3.timestamps) == 47 and np.allclose(np.diff(r3.timestamps), 1 / 24.)
    assert made["rt_nearest_monocular_predicted"] == ("round_trip", r3) and made["noquant_nearest_monocular_predicted"] == ("no_quant", r3)


def test_a_build_miss_exits_3_and_voids_only_a_declared_read(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "store")
    monkeypatch.setattr(X, "code_digest", lambda: "d" * 64)
    args = SimpleNamespace(built=str(tmp_path / "b"), draw=2, summary_file=str(tmp_path / "s.json"), void_prefix="v/void", smoke_train=0, part="oracle")
    assert X.finish_build(store, args, "oracle", dict(declared_read=True, rows=[]), ["s0: words differ"]) == 3
    assert store.exists(f"v/void/build-oracle-draw2-{'d' * 64}.json")
    smoke = SimpleNamespace(**dict(args.__dict__, built=str(tmp_path / "c"), summary_file=str(tmp_path / "t.json"), draw=3))
    assert X.finish_build(store, smoke, "oracle", dict(declared_read=False, rows=[]), ["s0: words differ"]) == 3
    assert not store.exists(f"v/void/build-oracle-draw3-{'d' * 64}.json")
    ok = SimpleNamespace(**dict(args.__dict__, built=str(tmp_path / "e"), summary_file=str(tmp_path / "u.json"), draw=4))
    assert X.finish_build(store, ok, "oracle", dict(declared_read=True, rows=[], notes=["1 of 2 non-empty clips ... non-gating"]), []) == 0
    index = json.loads((tmp_path / "e" / "oracle" / "draw4" / "index.json").read_text())
    assert index["reproduced"] is True and json.loads((tmp_path / "u.json").read_text()) == index
    assert index["rule_sha256"] == X.rule_sha256() and index["notes"] == ["1 of 2 non-empty clips ... non-gating"]
    rerun = SimpleNamespace(**dict(ok.__dict__, summary_file=str(tmp_path / "w.json"), store="r2", threads=1, smoke_train=0))
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: pytest.fail("a standing build must refuse before the store"))
    with pytest.raises(SystemExit, match="never reused"):                        # a build is never reused: a rerun needs a fresh --built
        X.run_build(rerun)
    with pytest.raises(SystemExit, match="not a passed build"):
        X.load_index(Path(args.built), "oracle", 2, True)
    assert X.load_index(Path(ok.built), "oracle", 4, True)["reproduced"] is True
    with pytest.raises(SystemExit, match="not a passed build"):
        X.load_index(Path(ok.built), "oracle", 4, False)                         # a smoke never reads a declared build, nor the reverse


def test_built_rows_follow_the_read_list():
    rows = [dict(sign=f"s{i}") for i in range(4)]
    records = [dict(sign=f"s{i}") for i in (2, 0, 3, 1)]
    assert [r["sign"] for r in X.built_rows(dict(rows=rows), records, True)] == ["s2", "s0", "s3", "s1"]
    with pytest.raises(SystemExit, match="other clips"):
        X.built_rows(dict(rows=rows[:3]), records, True)
    assert [r["sign"] for r in X.built_rows(dict(rows=rows), [dict(sign="c02-a"), dict(sign="c02-b")], False)] == ["s0", "s1"]
    with pytest.raises(SystemExit, match="holds 1 rows"):
        X.built_rows(dict(rows=rows[:1]), [dict(sign="a"), dict(sign="b")], False)


# ---- merge and verdict plumbing ----------------------------------------------------------------------------------------------------

def test_merge_and_verdict_on_a_smoke(tmp_path):
    files = []
    for instrument in X.INSTRUMENT_NAMES:
        write_reads(tmp_path / instrument, synthetic_reads(instrument=instrument))
        out = tmp_path / f"report-{instrument}.json"
        assert X.main(["merge", "--instrument", instrument, "--out-dir", str(tmp_path / instrument), "--output-file", str(out)]) == 0
        report = json.loads(out.read_text())
        assert report["smoke"] and report["clips"]["shared"] == 12 and report["alerts"] == []
        m = report["measures"]
        assert m["delta_r"]["likelihood"]["point"] < 0 and m["delta_o"]["likelihood"]["point"] < 0          # R4 below R3, O2 below O1 by construction
        assert m["delta_o"]["likelihood"]["point"] == pytest.approx(-.03, abs=1e-9)                      # O2 - O1 at predicted length, not at true length (-0.05)
        assert m["report_only"]["true_length_oracle"]["likelihood"]["point"] == pytest.approx(-.05, abs=1e-9)
        assert m["report_only"]["neutral_decode_against_round_trip"]["likelihood"]["point"] == pytest.approx(-.02, abs=1e-9)      # O4 - O2: report only
        assert report["rule_sha256"] == X.rule_sha256()
        assert m["q"]["point"] == pytest.approx(1 / 6, abs=1e-3)
        assert m["delta_r"]["likelihood"]["point"] == pytest.approx(-.02, abs=1e-4) and m["recon"]["likelihood"]["point"] == pytest.approx(-.01, abs=1e-4)
        assert report["levels"]["d1_oracle_nearest_true"]["blank"] == "blank" and report["levels"]["d1_oracle_nearest_predicted"]["blank"] == "blank_predicted"
        with pytest.raises(SystemExit, match="exists"):
            X.main(["merge", "--instrument", instrument, "--out-dir", str(tmp_path / instrument), "--output-file", str(out)])
        assert X.main(["check", "--report", str(out)]) == 0
        files.append(str(out))
    assert X.main(["verdict", "--reports", *files, "--output-file", str(tmp_path / "verdict.json")]) == 0
    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert verdict["outcome"]["decision"] is None and verdict["outcome"]["would_be"] in ("candidate", "closed", "unresolved")
    assert verdict["rule_sha256"] == X.rule_sha256() and verdict["notes"] == []


def test_merge_refuses_a_missing_or_foreign_form_and_a_declared_read_without_control(tmp_path):
    reads = synthetic_reads()
    write_reads(tmp_path / "a", {n: r for n, r in reads.items() if n != "d3_oracle_noquant_predicted"})
    with pytest.raises(SystemExit, match="missing forms"):
        X.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path / "a"), "--output-file", str(tmp_path / "r.json")])
    write_reads(tmp_path / "b", dict(reads, d3_oracle_noquant_predicted=dict(reads["d3_oracle_noquant_predicted"], instrument_name="mirror")))
    with pytest.raises(SystemExit, match="not v1's"):
        X.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path / "b"), "--output-file", str(tmp_path / "r.json")])
    write_reads(tmp_path / "c", synthetic_reads(declared=True))
    with pytest.raises(SystemExit, match="no passed control"):
        X.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path / "c"), "--output-file", str(tmp_path / "r.json")])


def declared_report(instrument, m, alerts=(), digest="d"):
    return dict(instrument_name=instrument, code_digest=digest, declared_read=True, alerts=list(alerts), measures=m, rule_sha256=X.rule_sha256())


def test_the_verdict_applies_the_rule_to_declared_reports(tmp_path):
    def verdict(reports, *extra):
        files = []
        for r in reports:
            path = tmp_path / f"{r['instrument_name']}-{len(list(tmp_path.iterdir()))}.json"
            path.write_text(json.dumps(r))
            files.append(str(path))
        out = tmp_path / f"v{len(list(tmp_path.iterdir()))}.json"
        assert X.main(["verdict", "--reports", *files, *extra, "--output-file", str(out)]) == 0
        return json.loads(out.read_text())["outcome"]
    assert verdict([declared_report("v1", CANDIDATE), declared_report("parent", CANDIDATE)])["decision"] == "candidate"
    assert verdict([declared_report("v1", CANDIDATE)], "--void", "parent")["decision"] == "unresolved"
    alerted = verdict([declared_report("v1", CANDIDATE), declared_report("parent", CANDIDATE, ["blank reads at or above real two-view"])])
    assert alerted["decision"] == "unresolved" and alerted["beside"]["parent"] == "failed" and alerted["failed"] == ["parent"]      # an alerted parent is read as failed
    assert verdict([declared_report("v1", CLOSED, ["150 shared clips, under 475"]), declared_report("parent", CLOSED)])["decision"] is None      # an alerted v1 decides nothing
    assert verdict([declared_report("v1", CLOSED)], "--failed", "parent", "mirror")["decision"] == "closed"
    with pytest.raises(SystemExit, match="each named once"):
        verdict([declared_report("v1", CLOSED)], "--void", "v1")


def test_check_flags_a_declared_report_without_control(tmp_path):
    (tmp_path / "r.json").write_text(json.dumps(dict(report_only=True, declared_read=True, alerts=[], control=None)))
    assert X.main(["check", "--report", str(tmp_path / "r.json")]) == 3


# ---- what is never read ----------------------------------------------------------------------------------------------------------

def test_the_script_never_names_c20_the_reserve_or_test():
    """No string the code acts on names C20, the reserve or How2Sign test; only the module docstring says they are not read."""
    import ast
    import re
    tree = ast.parse((ROOT / "scripts" / "tok_rt_read.py").read_text())
    doc = ast.get_docstring(tree, clean=False)
    strings = [n.value.lower() for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc]
    for word in (r"\bc20\b", r"\breserve\b", "test_rgb", "how2sign-test", "val_rgb", "asl-citizen", "asl_citizen", r"\bstem[ _-]?wiki"):
        assert not any(re.search(word, text) for text in strings), word


def logged_store(path):
    """A store in which every run's log stands: recover tests that plan more than once (their recovery markers never look still running)."""
    from signtranslator.data.text_motion_dataset import DirectoryStore

    class Logged(DirectoryStore):
        def exists(self, key):
            return "/logs/" in key or super().exists(key)
    return Logged(path)


RUNS = iter(range(10 ** 6))


def next_run():
    return f"R{next(RUNS)}"


# ---- the job, run with stand-ins for python, uv and timeout ----------------------------------------------------------------------

STUB = """#!/bin/bash
echo "$*" >> "$STUB_LOG"
if [[ "$*" == *" preflight "* && "${FAIL_PREFLIGHT:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *" start "* && "${FAIL_START:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *"recover --plan"* && "${FAIL_PLAN:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *" inputs "* && "${FAIL_INPUTS:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *"recover --plan"* ]]; then prev=""; for a in "$@"; do [ "$prev" = "--missing-file" ] && printf "%s" "${STUB_MISSING:-}" > "$a"; prev=$a; done; fi
if [[ "$*" == *"first-forms"* && "${FIRST_MISS:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"build --part oracle --draw 2"* && "$*" != *"--smoke-train"* && "${VOID_BUILD:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"build --part official"* && "$*" != *"--smoke-train"* && "${FAIL_BUILD:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *"build --part monocular"* && "$*" == *"--smoke-train"* && "${VOID_SMOKE_BUILD:-0}" = 1 ]]; then exit 3; fi
case "$*" in
  *smoke-*) exit 0 ;;
esac
if [[ "$*" == *"control --instrument v1"* && -n "${DISK_MARK:-}" ]]; then touch "$DISK_MARK"; fi
if [[ "$*" == *"control --instrument v1"* && "${VOID_V1:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"control --instrument parent"* && "${VOID_PARENT:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"control --instrument v1"* && "${BROKEN_V1_CONTROL:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *"read --instrument mirror"* && "${FAIL_MIRROR:-0}" = 1 ]]; then exit 1; fi
exit 0
"""


def run_job(tmp_path, **env):
    import os
    import stat
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    df = "#!/bin/bash\necho 'Filesystem 1024-blocks Used Available Capacity Mounted'\nif [ -n \"${DISK_MARK:-}\" ] && [ -e \"$DISK_MARK\" ]; then echo 'x 1 1 0 100% /'; else echo 'x 1 1 104857600 1% /'; fi\n"
    for name, text in (("python", STUB), ("uv", "#!/bin/bash\nexit 0\n"), ("timeout", "#!/bin/bash\nshift 3\nexec \"$@\"\n"), ("df", df)):
        path = bin_dir / name
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.log"
    log.write_text("")
    base = dict(PATH=f"{bin_dir}:{os.environ['PATH']}", VENV_BIN=str(bin_dir), ST_REPO=str(ROOT), WORK=str(tmp_path / "w"), R2ENV=str(tmp_path / "none"), STUB_LOG=str(log), MIN_FREE_GB="0", HOME=str(tmp_path))
    done = subprocess.run(["bash", str(JOB)], env=dict(base, **env), capture_output=True, text=True, timeout=120)
    return done.returncode, log.read_text().splitlines(), done.stdout


def d20_calls(calls):
    return [c for c in calls if "smoke-" not in c and "--smoke-train" not in c]


def test_the_job_script_guards():
    text = JOB.read_text()
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    assert 'EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}' in text and "run inputs --expect-gpu" in text
    smoke_end, full = text.index('if [ "${SMOKE:-0}" = 1 ]'), text.index("TOK_DECLARED is not set")
    assert smoke_end < full < text.index("run preflight") < text.index('builds "$W/built" "$R/build" ""')
    assert full < text.index("RECOVER_FROM:-") < text.index("run recover --plan") < text.index("run preflight")          # a recovery never reaches the preflight's reread
    assert '--declared-sha "$TOK_DECLARED"' in text
    assert "timeout -k 60" in text and "BUDGET_SECONDS:-10800" in text and "MIN_FREE_GB" in text and "df -Pk" in text and "READ_TIMEOUT:-3600" in text
    for limit in ("CONTROL_TIMEOUT", "MERGE_TIMEOUT", "UPLOAD_TIMEOUT"):
        assert f'run_in "${limit}"' in text, limit
    assert "4.5-5 h" in text
    assert not [line for line in text.splitlines() if " run upload " in f" {line.strip()} " or line.strip().startswith("run upload")]       # every upload has its own timeout
    assert all(f'--out-dir "{d}"' in text for d in ("$S", "$R")) and '--out-dir "$W/built"' not in text and '--out-dir "$W/smoke-built"' not in text
    assert "round20/tok-rt-read" in text
    for name in ("v1", "parent", "mirror"):
        assert name in text.split("INSTRUMENTS=${INSTRUMENTS:-")[1].split("}")[0]


def test_job_smoke_only(tmp_path):
    status, calls, out = run_job(tmp_path, SMOKE="1")
    assert status == 0 and "TOK-RT-READ-DONE 0" in out
    assert not [c for c in d20_calls(calls) if c.split()[1] in ("read", "control", "preflight", "build", "merge")]
    smoke_builds = [c for c in calls if c.split()[1] == "build"]
    assert len(smoke_builds) == 6 and all("--smoke-train 5" in c and "--void-prefix" not in c for c in smoke_builds)


def test_job_refuses_d20_without_the_declared_rule(tmp_path):
    status, calls, out = run_job(tmp_path)
    assert status == 1 and not any("preflight" in c for c in calls) and "TOK_DECLARED is not set" in out
    assert not [c for c in d20_calls(calls) if c.split()[1] == "build"]


def test_job_builds_then_reads_v1_first_and_all_three(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x")
    assert status == 0
    d20 = d20_calls(calls)
    builds = [c for c in d20 if c.split()[1] == "build"]
    assert len(builds) == 6 and all("--void-prefix" in c for c in builds)
    assert max(d20.index(c) for c in builds) < min(i for i, c in enumerate(d20) if c.split()[1] == "read")
    reads = [c for c in d20 if c.split()[1] == "read"]
    assert [(c.split("--instrument ")[1].split()[0], c.split("--forms ")[1].split()[0]) for c in reads] == [(n, f) for n in ("v1", "parent", "mirror") for f in ("control", "new")]


def uploads(calls):
    return [c.split("--prefix ")[1].split()[0] for c in calls if c.split()[1] == "upload"]


def test_job_stops_after_a_void_build_and_uploads_to_partial_only(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", VOID_BUILD="1")
    assert status == 3 and "TOK-RT-READ-DONE 3" in out and "the whole read is void" in out
    assert not [c for c in d20_calls(calls) if c.split()[1] in ("read", "control", "verdict")]
    up = uploads(calls)
    assert [u for u in up if "/smoke/" not in u] and all("/smoke/" in u or "/partial/" in u for u in up), up


def test_job_stops_after_a_failed_build(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", FAIL_BUILD="1")
    assert status == 1 and not [c for c in d20_calls(calls) if c.split()[1] == "read"]
    assert all("/smoke/" in u or "/partial/" in u for u in uploads(calls))


def test_job_stops_when_the_gpu_or_pins_do_not_hold(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", FAIL_INPUTS="1")
    assert status == 1 and "the GPU or the pins do not hold" in out
    assert not [c for c in calls if c.split()[1] in ("build", "read", "preflight")]


def test_job_checks_the_budget_and_disk_before_the_new_forms(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", MIN_FREE_GB="1", DISK_MARK=str(tmp_path / "full"))     # the disk fills during v1's control
    assert status == 1 and "GB free" in out
    d20 = d20_calls(calls)
    assert any("control --instrument v1" in c for c in d20) and not any("--forms new" in c for c in d20)


def test_job_passes_the_prefix_out_dir_and_a_rerun_cause_to_preflight(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", RERUN_CAUSE="the parent's control missed: fixed in abc")
    pre = [c for c in calls if c.split()[1] == "preflight"]
    assert status == 0 and len(pre) == 1 and "--prefix acquisition/2026-10-17-v1/youtube-asl-v1/round20/tok-rt-read " in pre[0]
    assert "--out-dir " in pre[0] and pre[0].endswith("--rerun-cause the parent's control missed: fixed in abc")
    status, calls, _ = run_job(tmp_path / "b", TOK_DECLARED="x")
    assert "--rerun-cause" not in [c for c in calls if c.split()[1] == "preflight"][0]


def test_a_smoke_build_miss_stops_the_job_before_d20(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", VOID_SMOKE_BUILD="1")
    assert status == 2 and not any("preflight" in c for c in calls)


def test_job_stops_after_a_void_v1_control(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", VOID_V1="1")
    assert status == 3 and "TOK-RT-READ-DONE 3" in out
    d20 = d20_calls(calls)
    assert not any("--forms new" in c for c in d20) and not any(c.split()[1] == "verdict" for c in d20)


def test_job_stops_when_v1s_control_does_not_run(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", BROKEN_V1_CONTROL="1")
    assert status == 1 and "the control did not run" in out
    assert not any("--forms new" in c for c in d20_calls(calls))


def test_job_keeps_v1s_outcome_after_a_void_parent_control(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", VOID_PARENT="1")
    assert status == 3
    d20 = d20_calls(calls)
    assert any("read --instrument v1 --forms new" in c for c in d20)
    assert not any("read --instrument parent --forms new" in c for c in d20)
    assert any("read --instrument mirror --forms new" in c for c in d20)
    verdict = [c for c in d20 if c.split()[1] == "verdict"]
    assert len(verdict) == 1 and "--void parent" in verdict[0] and "report-parent.json" not in verdict[0]


def test_job_names_a_failed_mirror_in_the_verdict(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", FAIL_MIRROR="1")
    verdict = [c for c in d20_calls(calls) if c.split()[1] == "verdict"]
    assert status == 1 and len(verdict) == 1 and "--failed mirror" in verdict[0]


def test_job_refuses_any_order_but_v1_first(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", INSTRUMENTS="parent v1 mirror")
    assert status == 1 and "v1 must read first" in out and calls == []


# ---- build controls, factored (each a miss that voids) -------------------------------------------------------------------------

def test_the_monocular_build_misses_on_any_predicted_frame_off_a10():
    records = [dict(sign="a"), dict(sign="b")]
    shard = dict(a=dict(frames_blank_predicted=40), b=dict(frames_blank_predicted=52))
    assert X.predicted_frame_misses(records, [40, 52], shard) == []
    assert X.predicted_frame_misses(records, [40, 53], shard) == ["b predicted frames 53 against a10's 52"]


def a10_clip(frames=40, planned=60, wrist=.123):
    return dict(frames_blank_predicted=frames, plans={X.VM.FORM: dict(predicted=None if planned is None else dict(frames=planned))}, motion={X.PREDICTED: dict(wrist_speed=wrist)})


def test_the_official_build_misses_on_frames_plan_and_wrist_speed():
    made = dict(state_frames=60, plan_frames=60, wrist=.123)
    assert X.official_misses("s", a10_clip(), 40, made) == []
    assert X.official_misses("s", a10_clip(), 41, made) == ["s predicted frames 41 against a10's 40"]
    assert X.official_misses("s", a10_clip(), 40, dict(made, wrist=.1230001)) == ["s: wrist speed 0.1230001 against a10's 0.123"]      # exactly, as variant_motion checks
    assert X.official_misses("s", a10_clip(), 40, dict(made, state_frames=61)) == ["s: 61 frames, plan 60, a10 60"]
    assert X.official_misses("s", a10_clip(planned=59), 40, made) == ["s: 60 frames, plan 60, a10 59"]
    assert X.official_misses("s", a10_clip(planned=None), 40, None) == []
    assert X.official_misses("s", a10_clip(), 40, None) == ["s: no words here, a planned composition in a10"]


def test_oracle_clip_refuses_a_fill_with_another_cut(monkeypatch):
    import round15_stage2 as r2
    from types import SimpleNamespace
    monkeypatch.setattr(r2, "plan_words", lambda words, model, vocab: dict(weights=[1.] * len(words)))

    def material(job, clip, pools, *, loaded, load, rule, timing, fractions, margin, tighten, records):
        fill = loaded[records[0]["sign"]][0]
        return dict(segments=[dict(word=w, sign=r["sign"], corpus=r["corpus"], lo=1, hi=8 if fill == "noquant" else 9, reason="entry") for w, r in zip(job["words"], records)])
    monkeypatch.setattr(r2, "oracle_material", material)
    monkeypatch.setattr("signtranslator.generation.composition_v2.predicted_seconds", lambda duration, text: 40 / 24.)

    class Real:
        def of(self, entry):
            return dict(sign=f"r-{entry}", corpus="wlasl-text-r6"), entry
    ctx = SimpleNamespace(plan_model=None, vocab=None, fractions=None, model=None, duration=None)
    with pytest.raises(SystemExit, match="another cut"):
        X.oracle_clip(stored_row(composition_words=["a"]), ctx, Real(), lambda fill, r, st, e: [fill] * 20, 55, lambda m, j, sec, sid: FakeState(int(round(sec * 24))))


def test_an_empty_row_reads_as_the_blank_at_the_forms_length():
    from tests.test_path_read import monocular_state
    ref = monocular_state(0, frames=30)
    blank = X.load_built(Path("/nonexistent"), "oracle", 1, "nearest_predicted", dict(empty=True), ref, 47)
    assert len(blank.timestamps) == 47


def test_build_notes_carry_the_non_gating_alert_and_refuse_other_builds(tmp_path):
    good = dict(code_digest="d", declared_read=True, reproduced=True, notes=["3 of 494 non-empty clips ... non-gating"])
    (tmp_path / "build-oracle-1.json").write_text(json.dumps(good))
    (tmp_path / "build-official.json").write_text(json.dumps(dict(good, notes=[])))
    paths = [str(tmp_path / "build-oracle-1.json"), str(tmp_path / "build-official.json")]
    assert X.build_notes(paths, "d", True) == ["build-oracle-1: 3 of 494 non-empty clips ... non-gating"]
    for bad in (dict(good, code_digest="e"), dict(good, declared_read=False), dict(good, reproduced=False)):
        (tmp_path / "x.json").write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="not a passed build"):
            X.build_notes([str(tmp_path / "x.json")], "d", True)


# ---- merge alerts and refusals -----------------------------------------------------------------------------------------------------

def test_merge_alerts_at_their_edges():
    reads = synthetic_reads()
    assert X.merge_alerts(reads, 475, True) == []
    assert X.merge_alerts(reads, 474, True) == ["474 shared clips, under 475"]
    assert X.SHARED_FLOOR == 475
    tie = dict(reads, blank=dict(reads["blank"], hypotheses=list(reads["real_two_view"]["hypotheses"])))
    assert X.merge_alerts(tie, 500, True) == ["blank reads at or above real two-view"]         # at: inclusive
    assert X.merge_alerts(tie, 10, False) == []                                                # a smoke alerts nothing


def test_merge_reads_only_the_clips_every_form_shares(tmp_path):
    reads = synthetic_reads()
    reads["d2_oracle_nearest_predicted"] = X.restrict(reads["d2_oracle_nearest_predicted"], [f"s{i}" for i in range(11)])
    write_reads(tmp_path / "f", reads)
    assert X.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path / "f"), "--output-file", str(tmp_path / "r.json")]) == 0
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["clips"] == dict(list=12, shared=11) and report["measures"]["delta_r"]["clips"] == 11


def test_merge_refuses_a_smoke_mixed_with_a_declared_form_or_another_rule(tmp_path):
    reads = synthetic_reads()
    write_reads(tmp_path / "a", dict(reads, d1_oracle_nearest_true=dict(reads["d1_oracle_nearest_true"], declared_read=True)))
    with pytest.raises(SystemExit, match="smoke mixed"):
        X.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path / "a"), "--output-file", str(tmp_path / "r.json")])
    write_reads(tmp_path / "b", dict(reads, d1_oracle_nearest_true=dict(reads["d1_oracle_nearest_true"], rule_sha256="0" * 64)))
    with pytest.raises(SystemExit, match="another rule"):
        X.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path / "b"), "--output-file", str(tmp_path / "r.json")])


def test_the_verdict_refuses_mixed_code_rules_or_builds(tmp_path):
    def files(*reports):
        out = []
        for i, r in enumerate(reports):
            path = tmp_path / f"r{len(list(tmp_path.iterdir()))}-{i}.json"
            path.write_text(json.dumps(r))
            out.append(str(path))
        return out
    with pytest.raises(SystemExit, match="different code"):
        X.main(["verdict", "--reports", *files(declared_report("v1", CANDIDATE), declared_report("parent", CANDIDATE, digest="e")), "--output-file", str(tmp_path / "v.json")])
    with pytest.raises(SystemExit, match="another rule"):
        X.main(["verdict", "--reports", *files(declared_report("v1", CANDIDATE), dict(declared_report("parent", CANDIDATE), rule_sha256="0" * 64)), "--output-file", str(tmp_path / "v.json")])
    build = tmp_path / "build-oracle-2.json"
    build.write_text(json.dumps(dict(code_digest="d", declared_read=True, reproduced=True, notes=["2 of 494 ... non-gating"])))
    assert X.main(["verdict", "--reports", *files(declared_report("v1", CANDIDATE), declared_report("parent", CANDIDATE)), "--builds", str(build), "--output-file", str(tmp_path / "v.json")]) == 0
    verdict = json.loads((tmp_path / "v.json").read_text())
    assert verdict["outcome"]["decision"] == "candidate" and verdict["notes"] == ["build-oracle-2: 2 of 494 ... non-gating"]      # the alert does not gate
    assert verdict["rule_sha256"] == X.rule_sha256() and verdict["display"]["v1"]["delta_o"]["likelihood"]["point"] == -.03


def test_the_code_digest_covers_the_job_variant_motion_and_the_rule(monkeypatch):
    assert X.EXTRA_FILES == (X.JOB_FILE, "scripts/w5/variant_motion.py", "reports/tok_rt_rule.md")
    seen = {}
    monkeypatch.setattr(X.provenance, "code_digest", lambda extra_files=(): seen.setdefault("files", extra_files) and "z" * 64)
    X.code_digest.cache_clear()
    try:
        assert X.code_digest() == "z" * 64 and seen["files"] == X.EXTRA_FILES
    finally:
        X.code_digest.cache_clear()
    assert X.rule_sha256() == hashlib.sha256(X.RULE.read_bytes()).hexdigest()


# ---- preflight: write-once prefix, reading twice, the rerun cause ------------------------------------------------------------------

PLACE = dict(gpu="x")
DIGEST = "d" * 64


def test_preflight_refuses_any_key_outside_the_kept_folders(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "store")
    for key in ("D/smoke/1/verdict.json", "D/logs/smoke-1.log", "D/partial/1/smoke-1/report-v1.json"):
        store.put(key, json.dumps(dict(declared_read=False)).encode())
    X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "out", PLACE)
    for stray in ("D/verdict.json", "D/d20/report-v1.json", "D/build/build-official.json", "D/smokey/x.json"):
        store.put(stray, b"{}")
        with pytest.raises(SystemExit, match="stands outside"):
            X.check_rerun(store, "D", "D/void", DIGEST, "a cause", tmp_path / "out", PLACE)
        (tmp_path / "store" / stray).unlink()
    assert not (tmp_path / "out" / "rerun.json").exists()


def test_a_rerun_needs_a_cause_after_a_void(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "store")
    out = tmp_path / "out"
    store.put(f"D/void/parent-{'e' * 64}.json", b"{}")                                 # another code's void
    with pytest.raises(SystemExit, match="--rerun-cause"):
        X.check_rerun(store, "D", "D/void", DIGEST, None, out, PLACE)
    with pytest.raises(SystemExit, match="blank"):
        X.check_rerun(store, "D", "D/void", DIGEST, "  ", out, PLACE)
    X.check_rerun(store, "D", "D/void", DIGEST, "the parent's control missed: fixed X", out, PLACE)
    first = json.loads((out / "rerun.json").read_text())
    assert first["cause"] == "the parent's control missed: fixed X" and first["voided"] == [f"D/void/parent-{'e' * 64}.json"] and first["rule_sha256"] == X.rule_sha256()
    assert first["first_forms"] == {} and first["tolerance"] == dict(nll=1e-4, bleu_places=4)
    X.check_rerun(store, "D", "D/void", DIGEST, "another cause", out, PLACE)                 # written once
    assert json.loads((out / "rerun.json").read_text()) == first
    store.put(f"D/void/build-official-{DIGEST}.json", b"{}")                              # this code's own void: never again, cause or not
    with pytest.raises(SystemExit, match="void"):
        X.check_rerun(store, "D", "D/void", DIGEST, "a cause", tmp_path / "out2", PLACE)


# ---- the first v1 read stands ------------------------------------------------------------------------------------------------------

def put_v1(store, run, names, declared=True, digest=DIGEST, place=PLACE, control=True, reproduced=True, level_shift=0.):
    """v1's declared forms (and its control) as a run of the job leaves them under D/partial/<run>/d20/."""
    reads = synthetic_reads(declared=declared)
    for name in names:
        read = dict(reads[name], code_digest=digest, environment=place)
        if level_shift:
            read["nll"] = [[v + level_shift for v in row] for row in read["nll"]]
        store.put(f"D/partial/{run}/d20/v1/form-{name}.json", json.dumps(read).encode())
    if control:
        store.put(f"D/partial/{run}/d20/v1/control.json", json.dumps(dict(instrument="v1", reproduced=reproduced, code_digest=digest, rule_sha256=X.rule_sha256(), environment=place)).encode())
    return reads


def test_what_counts_as_a_seen_v1_artifact(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    put_v1(store, "T1", ["real_two_view", "d1_oracle_rt_nearest_predicted"], control=False)
    store.put("D/partial/T1/d20/report-v1.json", json.dumps(dict(declared_read=True)).encode())
    store.put("D/partial/T1/d20/report-parent.json", json.dumps(dict(declared_read=True)).encode())          # not v1's
    store.put("D/partial/T1/smoke-T1/v1/form-d1_oracle_rt_nearest_predicted.json", json.dumps(dict(declared_read=False)).encode())      # a smoke's
    store.put("D/partial/T1/d20/parent/form-d1_oracle_rt_nearest_predicted.json", json.dumps(dict(declared_read=True)).encode())       # the parent's
    put_v1(store, "T2", ["d2_oracle_noquant_predicted"], declared=False, control=False)                          # not declared
    runs = X.partial_v1(store, "D/")
    assert set(runs) == {"T1"} and set(runs["T1"]["forms"]) == {"real_two_view", "d1_oracle_rt_nearest_predicted"}
    assert X.seen_keys(runs["T1"]) == sorted(["D/partial/T1/d20/v1/form-d1_oracle_rt_nearest_predicted.json", "D/partial/T1/d20/report-v1.json"])     # a control form shows no outcome
    put_v1(store, "T3", [], control=True)
    assert X.seen_keys(X.partial_v1(store, "D/")["T3"]) == ["D/partial/T3/d20/v1/control.json"]
    store.put("D/partial/T4/d20/v1/control.json", json.dumps(dict(instrument="v1", reproduced=True, smoke=True)).encode())      # a smoke's control is no read
    assert "T4" not in X.partial_v1(store, "D/")


def test_probe_3b_a_stored_v1_report_refuses_a_rerun_even_with_a_cause(tmp_path):
    """The review's probe 3b: a declared report-v1.json under partial/T1 and a cause ('mirror crashed; same code') let a rerun read v1 again."""
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    store.put("D/partial/T1/d20/report-v1.json", json.dumps(dict(declared_read=True)).encode())
    for cause in (None, "mirror crashed; same code"):
        with pytest.raises(SystemExit, match="without its complete forms"):
            X.check_rerun(store, "D", "D/void", DIGEST, cause, tmp_path / "o", PLACE)
    alone = DirectoryStore(tmp_path / "v")
    alone.put("D/partial/T0/d20/verdict.json", json.dumps(dict(declared_read=True)).encode())                    # a verdict alone too
    with pytest.raises(SystemExit, match="verdict.json: a declared v1 report or verdict stands without its complete forms"):
        X.check_rerun(alone, "D", "D/void", DIGEST, "a cause", tmp_path / "o", PLACE)
    put_v1(store, "T1", X.FORMS)                                                                                 # with its complete forms: recover, never reread
    for cause in (None, "mirror crashed; same code"):
        with pytest.raises(SystemExit, match="recover --from partial/T1"):
            X.check_rerun(store, "D", "D/void", DIGEST, cause, tmp_path / "o", PLACE)
    assert not (tmp_path / "o" / "rerun.json").exists()


def test_probe_3d_v1_forms_without_a_report_are_seen(tmp_path):
    """The review's probe 3d: v1's new forms under partial/ with no report-v1.json or verdict were not seen, so a rerun needed no cause and re-read them freely."""
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    put_v1(store, "T1", list(X.CONTROL_FORMS) + ["nearest_monocular_predicted", "rt_nearest_monocular_predicted"])
    with pytest.raises(SystemExit, match="3 declared v1 artifacts"):
        X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "o", PLACE)
    X.check_rerun(store, "D", "D/void", DIGEST, "the budget ran out in v1's new forms", tmp_path / "o", PLACE)
    plan = json.loads((tmp_path / "o" / "rerun.json").read_text())
    assert plan["first_forms"] == {n: f"D/partial/T1/d20/v1/form-{n}.json" for n in ("nearest_monocular_predicted", "rt_nearest_monocular_predicted")}
    assert "D/partial/T1/d20/v1/control.json" in plan["declared_v1_seen"]


def test_a_complete_first_v1_read_is_never_reread(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    put_v1(store, "T2", X.FORMS)
    for cause in (None, "a cause"):
        with pytest.raises(SystemExit, match="complete under D/partial/T2/.*no rerun reads v1 again"):
            X.check_rerun(store, "D", "D/void", DIGEST, cause, tmp_path / "o", PLACE)
    runs = X.partial_v1(store, "D/")
    assert X.complete_v1(runs["T2"])
    for broken in (dict(runs["T2"], control=dict(runs["T2"]["control"], reproduced=False)), dict(runs["T2"], control=None),
                   dict(runs["T2"], forms={n: f for n, f in runs["T2"]["forms"].items() if n != "d4_oracle_noquant_predicted"}),
                   dict(runs["T2"], forms=dict(runs["T2"]["forms"], blank=dict(runs["T2"]["forms"]["blank"], code_digest="e" * 64))),
                   dict(runs["T2"], forms=dict(runs["T2"]["forms"], blank=dict(runs["T2"]["forms"]["blank"], environment=dict(gpu="y")))),
                   dict(runs["T2"], control=dict(runs["T2"]["control"], rule_sha256="0" * 64))):
        assert not X.complete_v1(broken)


def test_an_incomplete_first_v1_read_reruns_only_with_a_cause_in_its_own_code_and_place(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    put_v1(store, "T1", list(X.CONTROL_FORMS) + ["nearest_monocular_predicted"])
    put_v1(store, "T2", list(X.CONTROL_FORMS) + ["nearest_monocular_predicted", "official_predicted_recon"])        # a second run: the first stays first
    with pytest.raises(SystemExit, match="--rerun-cause"):
        X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "o", PLACE)
    with pytest.raises(SystemExit, match="other code or in another environment"):
        X.check_rerun(store, "D", "D/void", "e" * 64, "new code", tmp_path / "o", PLACE)
    with pytest.raises(SystemExit, match="other code or in another environment"):
        X.check_rerun(store, "D", "D/void", DIGEST, "another GPU", tmp_path / "o", dict(gpu="y"))
    X.check_rerun(store, "D", "D/void", DIGEST, "the pod was lost", tmp_path / "o", PLACE)
    assert json.loads((tmp_path / "o" / "rerun.json").read_text())["first_forms"] == {"nearest_monocular_predicted": "D/partial/T1/d20/v1/form-nearest_monocular_predicted.json",
                                                                                        "official_predicted_recon": "D/partial/T2/d20/v1/form-official_predicted_recon.json"}
    # a void v1 control and no new form: a cause, and new code is fine (nothing to reproduce)
    other = DirectoryStore(tmp_path / "t")
    put_v1(other, "T1", list(X.CONTROL_FORMS), reproduced=False)
    other.put(f"D/void/v1-{'e' * 64}.json", b"{}")
    X.check_rerun(other, "D", "D/void", DIGEST, "v1's control missed: fixed Z", tmp_path / "p", PLACE)
    assert json.loads((tmp_path / "p" / "rerun.json").read_text())["first_forms"] == {}


def first_forms_run(tmp_path, monkeypatch, shift=0., hyps=None):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    names = ["nearest_monocular_predicted", "d3_oracle_rt_nearest_predicted"]
    reads = put_v1(store, "T1", names)
    out = tmp_path / "v1"
    for name in names:
        fresh = dict(reads[name], environment=PLACE)
        if name == names[1]:
            fresh["nll"] = [[v + shift for v in row] for row in fresh["nll"]]
            if hyps:
                fresh["hypotheses"] = hyps(fresh["hypotheses"])
        P = out / f"form-{name}.json"
        P.parent.mkdir(parents=True, exist_ok=True)
        P.write_text(json.dumps(fresh))
    plan = tmp_path / "rerun.json"
    plan.write_text(json.dumps(dict(first_forms={n: f"D/partial/T1/d20/v1/form-{n}.json" for n in names})))
    status = X.main(["first-forms", "--out-dir", str(out), "--rerun-file", str(plan), "--void-prefix", "D/void"])
    return status, store, out, names


def test_a_rerun_within_tolerance_uses_the_first_forms(tmp_path, monkeypatch):
    status, store, out, names = first_forms_run(tmp_path, monkeypatch, shift=.99e-4)
    assert status == 0 and json.loads((out / "first-forms.json").read_text())["reproduced"] is True
    for name in names:
        assert (out / f"form-{name}.json").read_bytes() == store.get(f"D/partial/T1/d20/v1/form-{name}.json")       # the first forms are the ones used
        assert (out / "rerun" / f"form-{name}.json").exists()                                                    # the fresh ones kept beside them


@pytest.mark.parametrize("shift, hyps, why", [(1.1e-4, None, "per-clip NLL"), (0., lambda h: ["x"] + h[1:], "BLEU")])
def test_a_rerun_beyond_tolerance_voids_v1(tmp_path, monkeypatch, shift, hyps, why):
    status, store, out, names = first_forms_run(tmp_path, monkeypatch, shift=shift, hyps=hyps)
    result = json.loads((out / "first-forms.json").read_text())
    assert status == 3 and result["reproduced"] is False and any(why in m for m in result["misses"])
    assert store.exists(f"D/void/v1-{DIGEST}.json")
    assert json.loads((out / f"form-{names[1]}.json").read_text())["nll"] != json.loads(store.get(f"D/partial/T1/d20/v1/form-{names[1]}.json"))["nll"] or shift == 0.


def test_first_forms_without_a_plan_does_nothing(tmp_path):
    assert X.main(["first-forms", "--out-dir", str(tmp_path), "--rerun-file", str(tmp_path / "none.json"), "--void-prefix", "D/void"]) == 0
    (tmp_path / "rerun.json").write_text(json.dumps(dict(first_forms={})))
    assert X.main(["first-forms", "--out-dir", str(tmp_path), "--rerun-file", str(tmp_path / "rerun.json"), "--void-prefix", "D/void"]) == 0


def test_first_form_gap_needs_the_same_clips_code_and_place():
    reads = synthetic_reads(declared=True)
    a = dict(reads["nearest_monocular_predicted"], environment=PLACE)
    assert X.first_form_gap(a, json.loads(json.dumps(a))) == []
    assert X.first_form_gap(a, dict(a, signs=a["signs"][::-1])) == ["nearest_monocular_predicted: other clips or references"]
    assert X.first_form_gap(a, dict(a, code_digest="e" * 64)) == ["nearest_monocular_predicted: other code or another environment than the first read's"]
    edge = dict(a, nll=[[v + 1e-4 - 1e-12 for v in row] for row in a["nll"]])
    assert X.first_form_gap(a, edge) == []


def test_recover_finishes_a_complete_first_v1_read_without_rereading_it(tmp_path, monkeypatch):
    store = logged_store(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "check_declared", lambda sha: X.rule_sha256())
    monkeypatch.setattr(X, "SHARED_FLOOR", 5)
    put_v1(store, "T1", X.FORMS)
    parent = dict(declared_report("parent", CANDIDATE, digest=DIGEST), control=dict(reproduced=True))
    store.put("D/partial/T1/d20/report-parent.json", json.dumps(parent).encode())
    store.put("D/partial/T1/d20/build/build-oracle-1.json", json.dumps(dict(code_digest=DIGEST, declared_read=True, reproduced=True, notes=["2 of 494 ... non-gating"])).encode())
    out = tmp_path / "d20"
    common = ["--from", "partial/T1", "--prefix", "D", "--final-key", "D/verdict.json", "--declared-sha", "x", "--out-dir", str(out)]
    with pytest.raises(SystemExit, match="no complete declared v1 read"):
        X.main(["recover", *common[:1], "partial/T0", *common[2:], "--plan", "--missing-file", str(tmp_path / "m.txt"), "--run", next_run()])
    assert X.main(["recover", *common, "--plan", "--missing-file", str(tmp_path / "m.txt"), "--run", next_run()]) == 0
    assert (tmp_path / "m.txt").read_text() == "mirror\n"                                          # the parent's stored report stands; the mirror is missing
    assert sorted(p.name for p in (out / "v1").iterdir()) == sorted([f"form-{n}.json" for n in X.FORMS] + ["control.json"])
    assert X.main(["recover", *common, "--failed", "mirror"]) == 0
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["declared_read"] is True and verdict["outcome"]["decision"] in ("candidate", "closed", "unresolved") and verdict["failed"] == ["mirror"]
    assert verdict["recovered"]["source"] == "partial/T1" and len(verdict["recovered"]["v1_forms"]) == len(X.FORMS) and verdict["notes"] == ["build-oracle-1: 2 of 494 ... non-gating"]
    report = json.loads((out / "report-v1.json").read_text())
    assert report["measures"]["delta_o"]["likelihood"]["point"] == pytest.approx(-.03, abs=1e-9) and report["control"]["reproduced"] is True
    store.put("D/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="finished"):
        X.main(["recover", *common, "--plan", "--missing-file", str(tmp_path / "m.txt"), "--run", next_run()])


def test_recover_refuses_other_code_an_incomplete_read_or_a_used_out_dir(tmp_path, monkeypatch):
    store = logged_store(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "check_declared", lambda sha: X.rule_sha256())
    put_v1(store, "T1", X.FORMS)
    put_v1(store, "T2", [n for n in X.FORMS if n != "blank"])
    common = ["--prefix", "D", "--final-key", "D/verdict.json", "--declared-sha", "x", "--plan", "--missing-file", str(tmp_path / "m.txt"), "--run", "R0"]
    monkeypatch.setattr(X, "code_digest", lambda: "e" * 64)
    with pytest.raises(SystemExit, match="other code"):
        X.main(["recover", "--from", "partial/T1", "--out-dir", str(tmp_path / "a"), *common])
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    with pytest.raises(SystemExit, match="no complete"):
        X.main(["recover", "--from", "partial/T2", "--out-dir", str(tmp_path / "b"), *common])
    with pytest.raises(SystemExit, match="partial/<UTC>"):
        X.main(["recover", "--from", "T1", "--out-dir", str(tmp_path / "c"), *common])
    alerted = dict(declared_report("parent", CANDIDATE, ["150 shared clips, under 475"], digest=DIGEST), control=dict(reproduced=True))
    store.put("D/partial/T1/d20/report-parent.json", json.dumps(alerted).encode())
    assert X.main(["recover", "--from", "partial/T1", "--out-dir", str(tmp_path / "d"), *common]) == 0
    assert (tmp_path / "m.txt").read_text() == "mirror\n" and not (tmp_path / "d" / "report-parent.json").exists()      # an alerted report is carried failed, never read again
    assert json.loads((tmp_path / "d" / "recover-plan.json").read_text())["failed"] == ["parent"]
    with pytest.raises(SystemExit, match="fresh --out-dir"):
        X.main(["recover", "--from", "partial/T1", "--out-dir", str(tmp_path / "d"), *common])
    store.put("E/verdict.json", b"{}")                                                                             # the final key, wherever it is
    with pytest.raises(SystemExit, match="E/verdict.json exists"):
        X.main(["recover", "--from", "partial/T1", "--out-dir", str(tmp_path / "e"), *(["--final-key", "E/verdict.json"] + common[4:]), "--prefix", "D"])


def test_the_gate_reads_an_unrounded_delta_o_point():
    """ΔO at -0.019996 nats rounds to -0.02000 at 5 places, which would pass; unrounded it does not reach -0.020."""
    n = 20
    base = [read_of([5.] * n) for _ in range(4)]
    worse = [read_of([5.019996] * n) for _ in range(4)]
    idx = np.random.default_rng(0).integers(0, n, (50, n))
    didx = np.random.default_rng(1).integers(0, 4, (50, 4))
    delta_o = X.draw_pair(worse, base, idx, didx)
    assert delta_o["likelihood"]["point"] == pytest.approx(-.019996, abs=1e-9) and delta_o["likelihood"]["envelope"][1] < 0
    assert not X.gates(dict(CANDIDATE, delta_o=dict(CANDIDATE["delta_o"], likelihood=delta_o["likelihood"])), CANDIDATE)["candidate"]["oracle_likelihood"]


def test_preflight_refuses_a_finished_read_and_an_undeclared_rule(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "store")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: "d" * 64)
    argv = ["preflight", "--final-key", "E/verdict.json", "--void-prefix", "D/void", "--prefix", "D", "--out-dir", str(tmp_path / "out"), "--declared-sha", "x"]
    with pytest.raises(SystemExit):
        X.main(argv)                                                                     # the committed rule is not declared, or not this sha
    monkeypatch.setattr(X, "check_declared", lambda sha: "r" * 64)
    assert X.main(argv) == 0
    store.put("E/verdict.json", b"{}")                                                   # the final key, wherever it is
    with pytest.raises(SystemExit, match="finished"):
        X.main(argv)


def test_job_holds_a_rerun_to_v1s_first_forms_before_its_merge(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x")
    d20 = d20_calls(calls)
    first = [i for i, c in enumerate(d20) if c.split()[1] == "first-forms"]
    assert status == 0 and len(first) == 1 and "rerun.json" in d20[first[0]]
    assert d20.index(next(c for c in d20 if "read --instrument v1 --forms new" in c)) < first[0] < d20.index(next(c for c in d20 if "merge --instrument v1" in c))
    assert not any(c.split()[1] == "first-forms" for c in calls if "--smoke-train" in c or "smoke-" in c)
    status, calls, out = run_job(tmp_path / "b", TOK_DECLARED="x", FIRST_MISS="1")
    assert status == 3 and "does not reproduce its first stored forms" in out
    assert not any("merge --instrument v1" in c for c in d20_calls(calls)) and not any(c.split()[1] == "verdict" for c in d20_calls(calls))


def test_job_recovers_without_reading_v1(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="mirror")
    d20 = d20_calls(calls)
    assert status == 0
    assert not any(c.split()[1] == "preflight" for c in d20) and not any("--instrument v1" in c for c in d20)
    recover = [c for c in d20 if c.split()[1] == "recover"]
    assert len(recover) == 2 and "--plan" in recover[0] and "--plan" not in recover[1] and "--from partial/T1" in recover[1]
    assert [c.split("--forms ")[1].split()[0] for c in d20 if "read --instrument mirror" in c] == ["control", "new"] and not any("--instrument parent" in c for c in d20)
    assert d20.index(recover[1]) > max(i for i, c in enumerate(d20) if c.split()[1] in ("read", "merge"))
    assert [u for u in uploads(d20)] == ["acquisition/2026-10-17-v1/youtube-asl-v1/round20/tok-rt-read"]
    status, calls, _ = run_job(tmp_path / "b", TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="")
    d20 = d20_calls(calls)
    assert status == 0 and not any(c.split()[1] in ("build", "read") for c in d20)
    status, calls, _ = run_job(tmp_path / "c", TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="mirror", FAIL_MIRROR="1")
    assert status == 1 and "--failed mirror" in [c for c in d20_calls(calls) if c.split()[1] == "recover"][1]


def test_job_a_void_build_in_the_first_wait_loop_is_status_3(tmp_path):
    status, _, out = run_job(tmp_path, TOK_DECLARED="x", VOID_BUILD="1", BUILD_PROCS="2")      # oracle draw 2 is waited on inside the launch loop
    assert status == 3 and "the whole read is void" in out


# ---- review 3: the start marker, logs without figures, one pod at a time, recovery never re-reads ----------------------------------

def put_marker(store, run, digest=DIGEST, place=PLACE, logged=True):
    key = f"D/started/v1-{digest}-{run}.json"
    store.put(key, json.dumps(dict(code_digest=digest, rule_sha256=X.rule_sha256(), environment=place, run=run)).encode())
    if logged:
        store.put(f"D/logs/{run}.log", b"counts and status")
    return key


def test_started_is_a_kept_folder_and_a_marker_is_a_seen_v1_read(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    assert "started" in X.KEPT_FOLDERS
    store = DirectoryStore(tmp_path / "s")
    key = put_marker(store, "T1")
    with pytest.raises(SystemExit, match="--rerun-cause"):
        X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "o", PLACE)
    with pytest.raises(SystemExit, match="other code or another environment record"):
        X.check_rerun(store, "D", "D/void", "e" * 64, "new code", tmp_path / "o", PLACE)                   # no forms stored: the marker's code still holds
    with pytest.raises(SystemExit, match=r"environment record \(Python, torch, transformers, tokenizers, GPU\)"):
        X.check_rerun(store, "D", "D/void", DIGEST, "another GPU", tmp_path / "o", dict(gpu="y"))
    assert not (tmp_path / "o" / "rerun.json").exists()
    X.check_rerun(store, "D", "D/void", DIGEST, "the pod was lost before any form", tmp_path / "o", PLACE)
    plan = json.loads((tmp_path / "o" / "rerun.json").read_text())
    assert plan["started"] == [key] and key in plan["declared_v1_seen"] and "D/logs/T1.log" in plan["declared_v1_seen"]


def test_reviewer_probe_a_log_only_store_refuses_without_a_cause(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    store.put("D/logs/smoke-T0.log", b"smoke")
    X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "a", PLACE)                  # a smoke-only job's log is no read
    store.put("D/logs/T1.log", b"a declared job")
    with pytest.raises(SystemExit, match="1 declared v1 artifacts.*--rerun-cause"):
        X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "b", PLACE)
    X.check_rerun(store, "D", "D/void", DIGEST, "the job died after its preflight", tmp_path / "b", PLACE)
    assert json.loads((tmp_path / "b" / "rerun.json").read_text())["declared_v1_seen"] == ["D/logs/T1.log"]


def test_a_marker_without_a_log_may_still_be_running(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    put_marker(store, "T1", logged=False)
    for cause in (None, "a cause"):
        with pytest.raises(SystemExit, match="may still be running"):
            X.check_rerun(store, "D", "D/void", DIGEST, cause, tmp_path / "o", PLACE)
    with pytest.raises(SystemExit, match="may still be running"):
        X.check_rerun(store, "D", "D/void", DIGEST, "T2's pod 4xk2m9q7a1 is gone", tmp_path / "o", PLACE, ("T2",))
    with pytest.raises(SystemExit, match="record 'pod <id>'"):                                     # abandoning needs a cause with the pod id
        X.check_rerun(store, "D", "D/void", DIGEST, None, tmp_path / "o", PLACE, ("T1",))
    with pytest.raises(SystemExit, match="record 'pod <id>'"):
        X.check_rerun(store, "D", "D/void", DIGEST, "T1's pod is gone", tmp_path / "o", PLACE, ("T1",))
    X.check_rerun(store, "D", "D/void", DIGEST, "T1's pod 4xk2m9q7a1 is gone (runpodctl get pod)", tmp_path / "o", PLACE, ("T1",))
    assert json.loads((tmp_path / "o" / "rerun.json").read_text())["abandoned"] == ["T1"]
    store.put("D/started/v1-x.json", b"{}")
    with pytest.raises(SystemExit, match="not a start marker"):
        X.check_rerun(store, "D", "D/void", DIGEST, "a cause", tmp_path / "p", PLACE, ("T1",))


def start_args(tmp_path, run="T9", rerun=None):
    plan = tmp_path / "rerun.json"
    tmp_path.mkdir(parents=True, exist_ok=True)
    if rerun is not None:
        plan.write_text(json.dumps(dict(started=rerun)))
    return ["start", "--prefix", "D", "--run", run, "--rerun-file", str(plan)]


def test_start_writes_its_marker_once_and_refuses_a_second_pod(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X.P, "environment", lambda: PLACE)
    assert X.main(start_args(tmp_path)) == 0
    body = json.loads(store.get(f"D/started/v1-{DIGEST}-T9.json"))
    assert body["code_digest"] == DIGEST and body["environment"] == PLACE and body["rule_sha256"] == X.rule_sha256() and body["run"] == "T9"
    with pytest.raises(SystemExit, match="write-once"):
        X.main(start_args(tmp_path))
    with pytest.raises(SystemExit, match="another v1 read started"):                         # a second pod, whose preflight did not see T9's marker
        X.main(start_args(tmp_path / "b", run="T10"))
    assert not store.exists(f"D/started/v1-{DIGEST}-T10.json")
    assert X.main(start_args(tmp_path / "c", run="T11", rerun=[f"D/started/v1-{DIGEST}-T9.json"])) == 0      # seen and abandoned at its preflight


def test_start_stops_when_another_pod_started_at_the_same_moment(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    real = X.started_markers
    calls = []

    def racing(st, base):
        calls.append(1)
        if len(calls) == 2:
            put_marker(st, "T8", logged=False)                                                 # the other pod's marker lands between our list and our put
        return real(st, base)
    monkeypatch.setattr(X, "started_markers", racing)
    with pytest.raises(SystemExit, match="at the same time"):
        X.main(start_args(tmp_path))


def test_job_writes_the_start_marker_before_v1s_first_new_form_only(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x")
    d20 = d20_calls(calls)
    starts = [c for c in calls if c.split()[1] == "start"]
    assert status == 0 and len(starts) == 1 and "--run " in starts[0] and "rerun.json" in starts[0] and "round20/tok-rt-read" in starts[0]
    i = d20.index(starts[0])
    assert d20.index(next(c for c in d20 if "control --instrument v1" in c)) < i < d20.index(next(c for c in d20 if "read --instrument v1 --forms new" in c))
    status, calls, out = run_job(tmp_path / "b", TOK_DECLARED="x", FAIL_START="1")
    assert status == 1 and not any("read --instrument v1 --forms new" in c for c in d20_calls(calls)) and "start marker refused" in out
    status, calls, _ = run_job(tmp_path / "c", SMOKE="1")
    assert not any(c.split()[1] == "start" for c in calls)


def log_keys(calls):
    return [c.split("--key ")[1].split()[0] for c in calls if c.split()[1] == "upload-log"]


def test_job_logs_as_smoke_until_the_declared_preflight_passes(tmp_path):
    _, calls, _ = run_job(tmp_path, SMOKE="1")
    assert len(log_keys(calls)) == 1 and "/logs/smoke-" in log_keys(calls)[0]
    _, calls, _ = run_job(tmp_path / "b")                                                       # no declared rule
    assert "/logs/smoke-" in log_keys(calls)[0]
    _, calls, _ = run_job(tmp_path / "c", TOK_DECLARED="x", FAIL_PREFLIGHT="1")
    assert "/logs/smoke-" in log_keys(calls)[0]
    _, calls, _ = run_job(tmp_path / "d", TOK_DECLARED="x")
    key = log_keys(calls)[0]
    assert "/logs/" in key and "smoke-" not in key and key.endswith("Z.log")
    _, calls, _ = run_job(tmp_path / "e", TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="")
    assert "smoke-" not in log_keys(calls)[0]


def test_job_names_abandoned_runs_to_its_preflight(tmp_path):
    _, calls, _ = run_job(tmp_path, TOK_DECLARED="x", RERUN_CAUSE="T1's pod is gone", ABANDONED_RUNS="T1 T2")
    pre = next(c for c in calls if c.split()[1] == "preflight")
    assert pre.endswith("--abandoned-run T1 T2") and "--rerun-cause T1's pod is gone" in pre
    _, calls, _ = run_job(tmp_path / "b", TOK_DECLARED="x")
    assert "--abandoned-run" not in next(c for c in calls if c.split()[1] == "preflight")


FIGURE = re.compile(r"bleu|nll|delta|likelihood|quantiser|interval|envelope|\"q\"|\"point\"|-?\d+\.\d+", re.I)


def test_no_print_in_the_script_carries_an_outcome_figure():
    import ast
    source = (ROOT / "scripts" / "tok_rt_read.py").read_text()
    allowed = {"run_stored_check"}                                                              # a local check of the pins, never run by the job
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name not in allowed:
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "print":
                    text = ast.get_source_segment(source, call)
                    counted = re.sub(r"len\(\w+(\[[^\]]*\])?\)|result\[\"reproduced\"\]|\bnot misses\b|\bmisses=", "", text)          # counts and the reproduced flag are fine
                    assert text.startswith('print(f"ALERT {line}"') or not re.search(r"bleu|nll|delta|likelihood|measures|outcome\b|quantiser|result\b|\{[^}]*misses|misses\[|\(misses|\{note|\{line", counted, re.I), (node.name, text)


def test_the_subcommands_print_counts_and_status_only(tmp_path, monkeypatch, capsys):
    """Control, build, merge, check, verdict, first-forms and recover, run for real: their stdout carries no outcome figure."""
    test_a_control_miss_voids_the_instrument(tmp_path / "control", monkeypatch)
    test_merge_and_verdict_on_a_smoke(tmp_path / "merge")
    test_recover_finishes_a_complete_first_v1_read_without_rereading_it(tmp_path / "recover", monkeypatch)
    for shift, hyps, why in ((1.1e-4, None, "per-clip NLL"), (0., lambda h: ["x"] + h[1:], "BLEU")):
        test_a_rerun_beyond_tolerance_voids_v1(tmp_path / why.replace(" ", "-"), monkeypatch, shift, hyps, why)
    from signtranslator.data.text_motion_dataset import DirectoryStore
    from types import SimpleNamespace
    args = SimpleNamespace(built=str(tmp_path / "b"), draw=2, summary_file=str(tmp_path / "s.json"), void_prefix="v/void", smoke_train=0, part="oracle")
    X.finish_build(DirectoryStore(tmp_path / "st"), args, "oracle", dict(declared_read=True, rows=[], notes=["0.99 max gap ... non-gating"]), ["s0: NLL 5.12 vs 5.13"])
    out = capsys.readouterr().out
    assert out.count("\n") > 10
    bad = [line for line in out.splitlines() if FIGURE.search(line.replace("first-forms.json", "").replace("non-gating", ""))]
    assert bad == []


def test_job_stdout_carries_no_figure(tmp_path):
    for env in (dict(TOK_DECLARED="x"), dict(TOK_DECLARED="x", VOID_PARENT="1", FAIL_MIRROR="1"), dict(TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="mirror")):
        _, _, out = run_job(tmp_path / str(len(env)), **env)
        assert "TOK-RT-READ-DONE" in out and not [line for line in out.splitlines() if FIGURE.search(line)], env


def put_report(store, run, name, alerts=(), control=True, digest=DIGEST):
    body = dict(declared_report(name, CANDIDATE, alerts, digest=digest), control=dict(reproduced=control))
    store.put(f"D/partial/{run}/d20/report-{name}.json", json.dumps(body).encode())


@pytest.mark.parametrize("setup, expect", [
    (lambda st: None, ("missing", None)),
    (lambda st: put_report(st, "T1", "parent"), ("reuse", "D/partial/T1/d20/report-parent.json")),
    (lambda st: put_report(st, "T1", "parent", ["150 shared clips, under 475"]), ("failed", None)),
    (lambda st: put_report(st, "T1", "parent", digest="e" * 64), ("failed", None)),
    (lambda st: put_report(st, "T1", "parent", control=False), ("failed", None)),
    (lambda st: (put_report(st, "T1", "parent", ["alert"]), put_report(st, "T2", "parent")), ("failed", None)),          # the earliest report decides
    (lambda st: (put_report(st, "T1", "parent"), put_report(st, "T2", "parent", ["alert"])), ("reuse", "D/partial/T1/d20/report-parent.json")),
    (lambda st: st.put("D/partial/T1/d20/parent/form-blank.json", b"{}"), ("failed", None)),                             # forms without a report
    (lambda st: st.put("D/partial/T1/d20/parent/control.json", json.dumps(dict(reproduced=False)).encode()), ("void", None)),
    (lambda st: st.put("D/partial/T1/d20/parent/control.json", json.dumps(dict(reproduced=True)).encode()), ("failed", None)),
    (lambda st: st.put(f"D/void/parent-{DIGEST}.json", b"{}"), ("void", None)),
    (lambda st: (put_report(st, "T1", "parent"), st.put(f"D/void/parent-{DIGEST}.json", b"{}")), ("void", None)),
    (lambda st: st.put(f"D/void/parent-{'e' * 64}.json", b"{}"), ("missing", None)),                                    # another code's void
    (lambda st: st.put("D/partial/T1/smoke-T1/parent/form-blank.json", b"{}"), ("missing", None)),                       # a smoke's
    (lambda st: put_report(st, "T1", "mirror", ["alert"]), ("missing", None)),                                           # the other instrument's
])
def test_instrument_status_reads_every_partial_run(tmp_path, setup, expect):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    setup(store)
    assert X.instrument_status(store, "D/", "parent", DIGEST, X.rule_sha256()) == expect


def test_instrument_status_skips_a_recoverys_copied_reports_only(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    put_report(store, "T5", "parent")
    store.put("D/partial/T5/d20/recovered-from.json", json.dumps(dict(copied=["report-parent.json", "v1/control.json"])).encode())
    assert X.instrument_status(store, "D/", "parent", DIGEST, X.rule_sha256()) == ("missing", None)
    put_report(store, "T5", "mirror", ["alert"])                                                   # read fresh in that recovery: its own
    assert X.instrument_status(store, "D/", "mirror", DIGEST, X.rule_sha256()) == ("failed", None)


def recover_store(tmp_path, monkeypatch):
    store = logged_store(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "check_declared", lambda sha: X.rule_sha256())
    monkeypatch.setattr(X, "SHARED_FLOOR", 5)
    put_v1(store, "T1", X.FORMS)
    return store


def recover_argv(out, source="partial/T1", plan=True, missing=None):
    argv = ["recover", "--from", source, "--prefix", "D", "--final-key", "D/verdict.json", "--declared-sha", "x", "--out-dir", str(out)]
    return argv + (["--plan", "--missing-file", str(missing), "--run", next_run()] if plan else [])


def test_reviewer_probe_an_alerted_parent_and_a_void_mirror_are_never_read_again(tmp_path, monkeypatch):
    store = recover_store(tmp_path, monkeypatch)
    put_report(store, "T1", "parent", ["150 shared clips, under 475"])
    store.put("D/partial/T1/d20/mirror/control.json", json.dumps(dict(instrument="mirror", reproduced=False)).encode())
    store.put(f"D/void/mirror-{DIGEST}.json", b"{}")
    out, missing = tmp_path / "d20", tmp_path / "m.txt"
    assert X.main(recover_argv(out, missing=missing)) == 0
    plan = json.loads((out / "recover-plan.json").read_text())
    assert missing.read_text() == "" and plan["failed"] == ["parent"] and plan["void"] == ["mirror"] and plan["missing"] == [] and plan["reused"] == {}
    assert not (out / "report-parent.json").exists() and not (out / "report-mirror.json").exists()
    with pytest.raises(SystemExit, match="only an instrument read fresh here"):
        X.main(recover_argv(out, plan=False) + ["--failed", "mirror"])
    (out / "report-parent.json").write_text("{}")                                                  # a re-read slipped in
    with pytest.raises(SystemExit, match="never read again"):
        X.main(recover_argv(out, plan=False))
    (out / "report-parent.json").unlink()
    assert X.main(recover_argv(out, plan=False)) == 0
    verdict = json.loads((out / "verdict.json").read_text())
    assert verdict["failed"] == ["parent"] and verdict["void"] == ["mirror"] and verdict["recovered"]["instruments"] == dict(parent="failed", mirror="void")
    assert verdict["outcome"]["decision"] != "candidate"                                           # condition 4 needs a usable parent


def test_recover_reuses_the_first_standing_reports_and_marks_its_copies(tmp_path, monkeypatch):
    store = recover_store(tmp_path, monkeypatch)
    put_report(store, "T1", "parent")
    out, missing = tmp_path / "d20", tmp_path / "m.txt"
    assert X.main(recover_argv(out, missing=missing)) == 0
    marked = json.loads((out / "recovered-from.json").read_text())
    assert marked["source"] == "partial/T1" and "report-parent.json" in marked["copied"] and "v1/control.json" in marked["copied"]
    assert len([c for c in marked["copied"] if c.startswith("v1/form-")]) == len(X.FORMS)
    # the failed recovery's upload: a partial run holding copies of v1 and of the parent's report
    for path in sorted(out.rglob("*.json")):
        store.put(f"D/partial/T3/d20/{path.relative_to(out)}", path.read_bytes())
    assert set(X.partial_v1(store, "D/")) == {"T1"}                                                 # its v1 copies are no source and no first read
    with pytest.raises(SystemExit, match="no complete declared v1 read"):
        X.main(recover_argv(tmp_path / "x", source="partial/T3", missing=missing))
    assert X.instrument_status(store, "D/", "parent", DIGEST, X.rule_sha256()) == ("reuse", "D/partial/T1/d20/report-parent.json")
    assert X.main(recover_argv(tmp_path / "again", missing=missing)) == 0                          # a later recovery reuses the same first report
    assert json.loads((tmp_path / "again" / "recover-plan.json").read_text())["reused"] == dict(parent="D/partial/T1/d20/report-parent.json")
    with pytest.raises(SystemExit, match="recover --from partial/T1"):
        X.check_rerun(store, "D", "D/void", DIGEST, "a cause", tmp_path / "o", PLACE)


def test_recover_from_names_only_the_earliest_complete_run(tmp_path, monkeypatch):
    store = recover_store(tmp_path, monkeypatch)
    put_v1(store, "T2", X.FORMS)
    put_v1(store, "T0", [n for n in X.FORMS if n != "blank"])                                       # earlier, but not complete
    with pytest.raises(SystemExit, match=r"not the earliest complete v1 read \(partial/T1\)"):
        X.main(recover_argv(tmp_path / "a", source="partial/T2", missing=tmp_path / "m.txt"))
    assert X.main(recover_argv(tmp_path / "b", missing=tmp_path / "m.txt")) == 0


def test_the_rule_says_only_the_mirror_is_report_only_and_names_the_environment_record():
    rule = (ROOT / "reports" / "tok_rt_rule.md").read_text()
    assert "same GPU type" not in rule and "The parent and the mirror are report only" not in rule
    assert "Only the mirror is report only" in rule and "The parent decides condition 4" in rule
    assert rule.count("environment record (Python, torch, transformers, tokenizers, GPU)") >= 2
    for word in ("started/", "recovered-from.json", "logs/smoke-<UTC>.log", "--abandoned-run", "earliest complete run"):
        assert word in rule, word
    text = (ROOT / "scripts" / "tok_rt_read.py").read_text() + JOB.read_text()
    assert "GPU type" not in text.replace("the GPU type the stored forms were read on", "").replace('"the GPU type, the pins', "") and "are report only" not in text


# ---- review 4: upload order and the commit key, interrupted uploads, the recovery marker, the declared instruments -------------------

def cut_store(path, limit=10 ** 9):
    """A store whose put fails after ``limit`` writes: a pod killed mid-upload. Every run's log stands (see ``logged_store``)."""
    base = type(logged_store(path))

    class Cut(base):
        left = limit
        puts: list = []

        def put(self, key, payload):
            if self.left <= 0:
                raise RuntimeError("the pod died mid-upload")
            self.left -= 1
            self.puts.append(key)
            return super().put(key, payload)
    store = Cut(path)
    store.puts = []
    return store


def job_out(root, monkeypatch):
    """A finished declared job's out/d20: v1's forms and control, the parent's and mirror's forms and controls, a build, three standing reports, a verdict."""
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "SHARED_FLOOR", 5)
    out = root / "out" / "d20"
    reads = synthetic_reads(declared=True)
    for name in X.FORMS:
        (out / "v1").mkdir(parents=True, exist_ok=True)
        (out / "v1" / f"form-{name}.json").write_text(json.dumps(dict(reads[name], code_digest=DIGEST, environment=PLACE)))
    (out / "v1" / "control.json").write_text(json.dumps(dict(instrument="v1", reproduced=True, code_digest=DIGEST, rule_sha256=X.rule_sha256(), environment=PLACE)))
    for name in ("parent", "mirror"):
        (out / name).mkdir()
        (out / name / "form-blank.json").write_text(json.dumps(dict(declared_read=True, instrument=name)))
        (out / name / "control.json").write_text(json.dumps(dict(instrument=name, reproduced=True)))
        (out / f"report-{name}.json").write_text(json.dumps(dict(declared_report(name, CANDIDATE, digest=DIGEST), control=dict(reproduced=True))))
    (out / "build").mkdir()
    (out / "build" / "build-oracle-1.json").write_text(json.dumps(dict(code_digest=DIGEST, declared_read=True, reproduced=True, notes=[])))
    (out / "rerun.json").write_text(json.dumps(dict(cause="none")))
    assert X.merge_instrument(out / "v1", "v1", out / "report-v1.json", PLACE) == 0
    (out / "verdict.json").write_text(json.dumps(dict(declared_read=True, outcome=dict(decision="unresolved"))))
    return out


def upload(store, monkeypatch, out_dir, prefix, *flags):
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    return X.main(["upload", *flags, "--out-dir", str(out_dir), "--prefix", prefix])


def test_the_upload_order_puts_v1_first_and_the_verdict_last():
    rels = ["verdict.json", "report-v1.json", "report-parent.json", "build/build-oracle-1.json", "mirror/control.json", "parent/form-blank.json", "v1/control.json",
            "v1/form-blank.json", "v1/first-forms.json", "v1/rerun/form-blank.json", "recovered-from.json", "rerun.json"]
    assert sorted(rels, key=X.upload_rank) == ["recovered-from.json", "v1/form-blank.json", "v1/rerun/form-blank.json", "v1/control.json", "v1/first-forms.json",
                                               "mirror/control.json", "parent/form-blank.json", "build/build-oracle-1.json", "rerun.json", "report-parent.json", "report-v1.json",
                                               "verdict.json"]
    partial = sorted(["d20/report-v1.json", "d20/v1/form-x.json", "smoke-T/v1/form-x.json", "d20/v1/control.json", "d20/recovered-from.json"], key=X.upload_rank)
    assert partial.index("d20/recovered-from.json") == 0 and partial.index("d20/report-v1.json") == 4


def test_the_final_upload_is_write_once_with_the_verdict_last(tmp_path, monkeypatch):
    out = job_out(tmp_path / "w", monkeypatch)
    (out / "recover-plan.json").write_text("{}")
    store = cut_store(tmp_path / "s")
    assert upload(store, monkeypatch, out, "D") == 0
    assert store.puts[-1] == "D/verdict.json" and not store.exists("D/recover-plan.json")              # a recovery's notes stay out of the final keys
    assert [k for k in store.puts if "/v1/" in k][-1] == "D/v1/control.json" and store.puts.index("D/v1/control.json") < store.puts.index("D/parent/control.json")
    assert max(store.puts.index(k) for k in store.puts if "/v1/form-" in k) < store.puts.index("D/v1/control.json")
    assert min(store.puts.index(k) for k in store.puts if "report-" in k) > max(store.puts.index(k) for k in store.puts if "report-" not in k and k != "D/verdict.json")
    again = cut_store(tmp_path / "s")
    for flags in ((), ("--resume",)):
        with pytest.raises(SystemExit, match="finished"):
            upload(again, monkeypatch, out, "D", *flags)
    assert again.puts == []
    (out / "verdict.json").unlink()
    with pytest.raises(SystemExit, match="no verdict.json"):
        upload(cut_store(tmp_path / "t"), monkeypatch, out, "D")
    partial = cut_store(tmp_path / "p")
    assert upload(partial, monkeypatch, out.parent, "D/partial/T1", "--partial") == 0 and partial.exists("D/partial/T1/d20/recover-plan.json")


def test_a_resumed_upload_skips_identical_keys_and_refuses_a_differing_one(tmp_path, monkeypatch):
    out = job_out(tmp_path / "w", monkeypatch)
    store = cut_store(tmp_path / "s", limit=5)
    with pytest.raises(RuntimeError):
        upload(store, monkeypatch, out, "D")
    store.left = 10 ** 9
    with pytest.raises(SystemExit, match="exists \\(write-once\\)"):
        upload(store, monkeypatch, out, "D")                                                         # a plain final upload never resumes
    first = list(store.puts)
    store.put(first[2], b"other bytes")
    store.puts.clear()
    with pytest.raises(SystemExit, match="other bytes"):
        upload(store, monkeypatch, out, "D", "--resume")
    assert store.puts == []                                                                          # refused whole
    store.put(first[2], (out / first[2][2:]).read_bytes())
    store.puts.clear()
    assert upload(store, monkeypatch, out, "D", "--resume") == 0
    assert not set(first) & set(store.puts) and store.puts[-1] == "D/verdict.json"


def classify(store, out):
    try:
        X.check_rerun(store, "D", "D/void", DIGEST, "the pod died in its partial upload", out, PLACE)
        return "rerun"
    except SystemExit as stop:
        assert "recover --from partial/T1" in str(stop), str(stop)                                   # never an orphan report, never anything else
        return "recover"


def test_probe4b_an_interrupted_partial_upload_leaves_a_rerun_or_a_recovery_never_an_orphan(tmp_path, monkeypatch):
    out = job_out(tmp_path / "w", monkeypatch)
    total = len(X.ordered_uploads(out.parent, "D/partial/T1", final=False))
    seen = []
    for n in range(total + 1):
        store = cut_store(tmp_path / f"s{n}", limit=n)
        try:
            upload(store, monkeypatch, out.parent, "D/partial/T1", "--partial")
        except RuntimeError:
            pass
        seen.append(classify(store, tmp_path / f"o{n}"))
    assert seen == sorted(seen, key=["rerun", "recover"].index) and set(seen) == {"rerun", "recover"}       # once complete, always complete
    assert seen.index("recover") == 1 + max(i for i, (_, k) in enumerate(X.ordered_uploads(out.parent, "D/partial/T1", final=False)) if k.endswith("/v1/control.json"))


def finish_recovery(store, monkeypatch, tmp_path, out, source="partial/T1", fresh=None):
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "check_declared", lambda sha: X.rule_sha256())
    assert X.main(recover_argv(out, source=source, missing=tmp_path / f"m-{out.parent.name}.txt")) == 0
    for name, body in (fresh or {}).items():
        (out / name).mkdir(exist_ok=True)
        (out / name / "control.json").write_text(json.dumps(dict(instrument=name, reproduced=True)))
        (out / f"report-{name}.json").write_text(json.dumps(body))
    assert X.main(recover_argv(out, source=source, plan=False)) == 0
    return json.loads((out / "recover-plan.json").read_text())


def test_probe4b_an_interrupted_final_upload_is_finished_by_a_recovery(tmp_path, monkeypatch):
    out = job_out(tmp_path / "w", monkeypatch)
    keys = X.ordered_uploads(out, "D", final=True)
    cuts = sorted({1, len(keys) - 1} | {i for i in range(1, len(keys)) if X.upload_rank(keys[i][1][2:])[0] != X.upload_rank(keys[i - 1][1][2:])[0]})
    for n in cuts:
        store = cut_store(tmp_path / f"s{n}")
        upload(store, monkeypatch, out.parent, "D/partial/T1", "--partial")                          # the exit trap's upload, complete
        store.left = n
        with pytest.raises(RuntimeError):
            upload(store, monkeypatch, out, "D")
        store.left = 10 ** 9
        landed = {k: store.get(k) for _, k in keys[:n]}
        with pytest.raises(SystemExit, match="stands outside"):
            X.check_rerun(store, "D", "D/void", DIGEST, "a cause", tmp_path / f"o{n}", PLACE)
        rec = tmp_path / f"r{n}" / "out" / "d20"
        plan = finish_recovery(store, monkeypatch, tmp_path, rec)
        assert plan["resumes"] == "T1" and plan["reused"] == dict(parent="D/partial/T1/d20/report-parent.json", mirror="D/partial/T1/d20/report-mirror.json")
        assert upload(store, monkeypatch, rec, "D", "--resume") == 0, n
        assert store.exists("D/verdict.json") and json.loads(store.get("D/verdict.json"))["recovered"]["source"] == "partial/T1"
        assert all(store.get(k) == v for k, v in landed.items()), n                                   # nothing that landed was rewritten


def test_an_interrupted_final_upload_with_other_bytes_or_no_source_finishes_nowhere(tmp_path, monkeypatch):
    out = job_out(tmp_path / "w", monkeypatch)
    store = cut_store(tmp_path / "s")
    upload(store, monkeypatch, out.parent, "D/partial/T1", "--partial")
    store.left = 3
    with pytest.raises(RuntimeError):
        upload(store, monkeypatch, out, "D")
    store.left = 10 ** 9
    store.put(store.puts[-1], b"tampered")
    monkeypatch.setattr(X, "check_declared", lambda sha: X.rule_sha256())
    with pytest.raises(SystemExit, match="byte for byte.*new prefix"):
        X.main(recover_argv(tmp_path / "r" / "out" / "d20", missing=tmp_path / "m.txt"))
    lone = cut_store(tmp_path / "lone")
    put_v1(lone, "T1", X.FORMS)
    lone.put("D/v1/form-blank.json", b"{}")                                                          # top-level keys with no partial run that holds them
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: lone)
    with pytest.raises(SystemExit, match="byte for byte"):
        X.main(recover_argv(tmp_path / "q" / "out" / "d20", missing=tmp_path / "m.txt"))
    lone.put("D/partial/T5/d20/v1/form-blank.json", b"{}")                                            # held by an unrelated run: not this source's
    with pytest.raises(SystemExit, match="byte for byte"):
        X.main(recover_argv(tmp_path / "q2" / "out" / "d20", missing=tmp_path / "m.txt"))
    lone.put("D/partial/T5/d20/recovered-from.json", json.dumps(dict(source="partial/T0", copied=[])).encode())      # a recovery of another source
    with pytest.raises(SystemExit, match="byte for byte"):
        X.main(recover_argv(tmp_path / "q3" / "out" / "d20", missing=tmp_path / "m.txt"))
    lone.put("D/partial/T5/d20/recovered-from.json", json.dumps(dict(source="partial/T1", copied=[])).encode())      # a recovery of this source: it continues
    assert X.main(recover_argv(tmp_path / "q4" / "out" / "d20", missing=tmp_path / "m.txt")) == 0
    assert json.loads((tmp_path / "q4" / "out" / "d20" / "recover-plan.json").read_text())["resumes"] == "T5"


def test_an_interrupted_recovery_upload_is_finished_by_a_second_recovery(tmp_path, monkeypatch):
    out = job_out(tmp_path / "w", monkeypatch)
    store = cut_store(tmp_path / "s")
    put_v1(store, "T1", X.FORMS)                                                                     # the first job died before its reports
    store.put("D/partial/T1/d20/report-parent.json", (out / "report-parent.json").read_bytes())
    first = tmp_path / "w1" / "out" / "d20"
    mirror = json.loads((out / "report-mirror.json").read_text())
    plan = finish_recovery(store, monkeypatch, tmp_path, first, fresh=dict(mirror=mirror))
    assert plan["missing"] == ["mirror"]
    keys = X.ordered_uploads(first, "D", final=True)
    for n in (keys.index(next(k for k in keys if "report-" in k[1])), len(keys) - 1):
        trial = cut_store(tmp_path / f"t{n}")
        for key in store.list("D/"):
            trial.put(key, store.get(key))
        trial.left = n
        with pytest.raises(RuntimeError):
            upload(trial, monkeypatch, first, "D", "--resume")
        trial.left = 10 ** 9
        upload(trial, monkeypatch, first.parent, "D/partial/T2", "--partial")                       # the trap's upload: marked recovered-from partial/T1
        assert set(X.partial_v1(trial, "D/")) == {"T1"}
        second = tmp_path / f"w2-{n}" / "out" / "d20"
        plan2 = finish_recovery(trial, monkeypatch, tmp_path, second)
        assert plan2["resumes"] == "T2" and plan2["reused"] == dict(parent="D/partial/T1/d20/report-parent.json", mirror="D/partial/T2/d20/report-mirror.json")
        assert upload(trial, monkeypatch, second, "D", "--resume") == 0 and trial.exists("D/verdict.json")
        with pytest.raises(SystemExit, match="T2: no complete declared v1 read"):                     # a recovery's run is never a source
            X.recover_source(trial, "D", "partial/T2")


def test_a_recovery_writes_its_marker_once_and_refuses_while_another_may_run(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "check_declared", lambda sha: X.rule_sha256())
    monkeypatch.setattr(X.P, "environment", lambda: PLACE)
    put_v1(store, "T1", X.FORMS)
    base = recover_argv(tmp_path / "a", missing=tmp_path / "m.txt")[:-2]
    with pytest.raises(SystemExit, match="needs the job's UTC"):
        X.main(base)
    assert X.main(base + ["--run", "R1"]) == 0
    body = json.loads(store.get(f"D/started/recover-{DIGEST}-R1.json"))
    assert body["source"] == "partial/T1" and body["code_digest"] == DIGEST and body["environment"] == PLACE and body["resumes"] is None
    assert X.started_markers(store, "D/") == [] and [m["run"] for m in X.started_markers(store, "D/", "recover")] == ["R1"]
    other = recover_argv(tmp_path / "b", missing=tmp_path / "m.txt")[:-2] + ["--run", "R2"]
    with pytest.raises(SystemExit, match="may still be running"):
        X.main(other)
    with pytest.raises(SystemExit, match="record 'pod <id>'"):
        X.main(other + ["--abandoned-run", "R1", "--cause", "R1 died"])
    assert not store.exists(f"D/started/recover-{DIGEST}-R2.json")
    assert X.main(other + ["--abandoned-run", "R1", "--cause", "pod 7f3kq9x2mz is gone (runpodctl get pod)"]) == 0
    assert json.loads(store.get(f"D/started/recover-{DIGEST}-R2.json"))["abandoned"] == ["R1"]
    for run in ("R1", "R2"):
        store.put(f"D/logs/{run}.log", b"")
    with pytest.raises(SystemExit, match="exists \\(write-once\\)"):
        X.main(recover_argv(tmp_path / "c", missing=tmp_path / "m.txt")[:-2] + ["--run", "R2"])
    assert X.main(recover_argv(tmp_path / "d", missing=tmp_path / "m.txt")[:-2] + ["--run", "R3"]) == 0     # logged recoveries do not block


def test_job_refuses_a_declared_read_without_all_three_instruments(tmp_path):
    for value in ("v1 parent", "v1 mirror parent", "v1  parent mirror", "v1 parent mirror v1"):
        status, calls, out = run_job(tmp_path / str(len(value)) / value.replace(" ", "_"), TOK_DECLARED="x", INSTRUMENTS=value)
        assert status == 1 and "exactly 'v1 parent mirror'" in out and not any(c.split()[1] in ("preflight", "recover") for c in calls), value
        assert not [c for c in d20_calls(calls) if c.split()[1] == "build"]
    status, _, _ = run_job(tmp_path / "smoke", SMOKE="1", INSTRUMENTS="v1 parent")
    assert status == 0                                                                             # a smoke may read fewer


def test_job_recovery_marks_its_run_and_resumes_its_upload(tmp_path):
    _, calls, _ = run_job(tmp_path, TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="", RERUN_CAUSE="pod 7f3kq9x2mz is gone", ABANDONED_RUNS="R1")
    plan = next(c for c in calls if "recover --plan" in c)
    assert "--run " in plan and plan.endswith("--abandoned-run R1 --cause pod 7f3kq9x2mz is gone")
    final = [c for c in calls if c.split()[1] == "upload" and "--prefix acquisition/2026-10-17-v1/youtube-asl-v1/round20/tok-rt-read " in c + " "]
    assert len(final) == 1 and "--resume" in final[0]
    _, calls, _ = run_job(tmp_path / "b", TOK_DECLARED="x", RECOVER_FROM="partial/T1", STUB_MISSING="")
    assert "--cause" not in next(c for c in calls if "recover --plan" in c) and "--abandoned-run" not in next(c for c in calls if "recover --plan" in c)
    status, calls, _ = run_job(tmp_path / "c", TOK_DECLARED="x", RECOVER_FROM="partial/T1", FAIL_PLAN="1")
    assert status == 1 and "smoke-" not in log_keys(calls)[0]                                       # the plan's marker always has its run's log
    _, calls, _ = run_job(tmp_path / "d", TOK_DECLARED="x")
    assert not any("--resume" in c for c in calls if c.split()[1] == "upload")


def test_the_rule_names_the_commit_key_the_new_prefix_and_the_pod_check():
    rule = (ROOT / "reports" / "tok_rt_rule.md").read_text()
    for words in ("`verdict.json` last. It is the commit key", "round20/tok-rt-read-2/", "The lock is never relaxed", "runpodctl get pod <id>", "`pod <id>` in the cause",
                  "started/recover-<code digest>-<UTC>.json", "byte-identical to the same file in one partial run", "`INSTRUMENTS=\"v1 parent mirror\"`"):
        assert words in rule, words
