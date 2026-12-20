"""Tokenizer round-trip read: the rule gate, the pinned sign of every likelihood difference, the declared arithmetic (paired
clip bootstrap, two-way bootstrap and t over draws, their envelope), every gate of the outcome by mutation, the controls
(a miss voids), the build controls, the merge and verdict plumbing, and the job's guards. No R2, no GPU, no instrument: the
pod's smoke runs those."""
import hashlib
import json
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


def test_the_committed_rule_is_not_yet_declared_and_names_no_clock_time():
    raw = X.RULE.read_bytes()
    assert X.RULE == ROOT / "reports" / "tok_rt_rule.md"
    assert b"DRAFT" not in raw.upper()[:4000]
    assert b"Status: not yet declared" in raw[:4000]
    with pytest.raises(SystemExit, match="not yet declared"):
        X.check_declared(hashlib.sha256(raw).hexdigest())
    import re
    assert not re.search(rb"\d{1,2}:\d{2}\s*UTC", raw)
    text = raw.decode()
    for figure in ("ΔO ≤ −0.020 nats", "ΔR ≤ −0.015 nats", "BLEU ≤ −0.30", "lower bound ≥ −0.010 nats", "lower bound ≥ −0.15", "C2 − C1 > 0.5 × ΔR", "q ≥ 0.5", "q ≤ 0.25", "t = 3.1824",
                   "2,000 resamples, seed 0", "fewer than 475 shared clips"):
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
    assert row["envelope"] == [min(row["t"][0], row["bootstrap"][0]), max(row["t"][1], row["bootstrap"][1])]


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
    assert X.quantiser_share(o1, o2, o3, idx, didx)["point"] == pytest.approx(.3)


# ---- the outcome: every gate, by mutation -----------------------------------------------------------------------------------

def lik(point, lo, hi, key="envelope"):
    return {"point": point, key: [lo, hi], "ci95": [lo, hi], "envelope": [lo, hi]}


def measures(delta_o=(-.030, -.045, -.015), delta_r=(-.020, -.030, -.010), bleu=(-.40, -.70, -.10), recon=-.002, q=.2):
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


@pytest.mark.parametrize("q, part", [(.5, "codebook or quantiser"), (.9, "codebook or quantiser"), (.25, "autoencoder (latent rate or decoder)"), (0., "autoencoder (latent rate or decoder)"),
                                     (.3, "not named: q is between 0.25 and 0.5"), (None, "not named: q is undefined")])
def test_the_part_named_by_q(q, part):
    assert X.named_part(dict(point=q)) == part


# ---- controls: exact, and a miss voids --------------------------------------------------------------------------------------------

def synthetic_read(name, n=12, instrument="v1", declared=False, level=0., draw=0, hyps_keep=1.):
    rng = np.random.default_rng(0)                    # the same clip noise in every form: differences are exactly the levels'
    refs = [" ".join(f"w{j}x{i}" for j in range(8)) for i in range(n)]
    keep = max(0, int(round(8 * hyps_keep)))
    noise = rng.normal(scale=.01, size=n)
    nll = np.stack([5. - level + noise, 6. + noise, 6.2 + noise], 1)
    return dict(form=name, instrument_name=instrument, declared_read=declared, list=dict(list="smoke:c02-train"), code_digest="d" * 64, environment=dict(gpu="x"),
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
            level = dict(stored=.35, nearest_predicted=.4, rt_nearest_predicted=.37, noquant_predicted=.375, nearest_true=.45, rt_nearest_true=.42)[kind] + .01 * k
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
    assert X.oracle_misses(row, made_of(row), None, 50) == ([], gap)           # the rebuilt state is reported, never a miss: d2's codes can flip between devices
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


def test_the_rebuild_tally_is_report_only():
    gaps = [dict(byte_identical=True, same_clock_and_marks=True, max_abs=0.), dict(byte_identical=False, same_clock_and_marks=True, max_abs=.13),
            dict(byte_identical=False, same_clock_and_marks=False, max_abs=None)]
    assert X.rebuild_tally(gaps) == dict(non_empty=3, byte_identical=1, same_clock_and_marks=2, within_1e5=1, max_abs_median=.065, max_abs_max=.13)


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
    assert X.finish_build(store, ok, "oracle", dict(declared_read=True, rows=[]), []) == 0
    index = json.loads((tmp_path / "e" / "oracle" / "draw4" / "index.json").read_text())
    assert index["reproduced"] is True and json.loads((tmp_path / "u.json").read_text()) == index
    rerun = SimpleNamespace(**dict(ok.__dict__, summary_file=str(tmp_path / "w.json")))
    assert X.stored_build(rerun) is True                                         # a passed build of this code is kept
    missed = SimpleNamespace(**dict(args.__dict__, summary_file=str(tmp_path / "x.json")))
    with pytest.raises(SystemExit, match="not a passed build"):
        X.stored_build(missed)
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
        assert m["delta_o"]["likelihood"]["point"] == pytest.approx(-.03, abs=.002)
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


def declared_report(instrument, m, alerts=()):
    return dict(instrument_name=instrument, code_digest="d", declared_read=True, alerts=list(alerts), measures=m)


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


# ---- the job, run with stand-ins for python, uv and timeout ----------------------------------------------------------------------

STUB = """#!/bin/bash
echo "$*" >> "$STUB_LOG"
if [[ "$*" == *"build --part oracle --draw 2"* && "$*" != *"--smoke-train"* && "${VOID_BUILD:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"build --part official"* && "$*" != *"--smoke-train"* && "${FAIL_BUILD:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *"build --part monocular"* && "$*" == *"--smoke-train"* && "${VOID_SMOKE_BUILD:-0}" = 1 ]]; then exit 3; fi
case "$*" in
  *smoke-*) exit 0 ;;
esac
if [[ "$*" == *"control --instrument v1"* && "${VOID_V1:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"control --instrument parent"* && "${VOID_PARENT:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *"read --instrument mirror"* && "${FAIL_MIRROR:-0}" = 1 ]]; then exit 1; fi
exit 0
"""


def run_job(tmp_path, **env):
    import os
    import stat
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for name, text in (("python", STUB), ("uv", "#!/bin/bash\nexit 0\n"), ("timeout", "#!/bin/bash\nshift 3\nexec \"$@\"\n")):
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
    assert smoke_end < full < text.index("run preflight") < text.index('builds "$W/built"')
    assert '--declared-sha "$TOK_DECLARED"' in text
    assert "timeout -k 60" in text and "BUDGET_SECONDS:-10800" in text and "MIN_FREE_GB" in text and "df -Pk" in text and "READ_TIMEOUT:-3600" in text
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
    status, calls, _ = run_job(tmp_path)
    assert status == 1 and not any("preflight" in c for c in calls)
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


def test_job_stops_after_a_void_build(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", VOID_BUILD="1")
    assert status == 3 and "TOK-RT-READ-DONE 3" in out and "the whole read is void" in out
    assert not [c for c in d20_calls(calls) if c.split()[1] in ("read", "control", "verdict")]


def test_job_stops_after_a_failed_build(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", FAIL_BUILD="1")
    assert status == 1 and not [c for c in d20_calls(calls) if c.split()[1] == "read"]


def test_a_smoke_build_miss_stops_the_job_before_d20(tmp_path):
    status, calls, _ = run_job(tmp_path, TOK_DECLARED="x", VOID_SMOKE_BUILD="1")
    assert status == 2 and not any("preflight" in c for c in calls)


def test_job_stops_after_a_void_v1_control(tmp_path):
    status, calls, out = run_job(tmp_path, TOK_DECLARED="x", VOID_V1="1")
    assert status == 3 and "TOK-RT-READ-DONE 3" in out
    d20 = d20_calls(calls)
    assert not any("--forms new" in c for c in d20) and not any(c.split()[1] == "verdict" for c in d20)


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
