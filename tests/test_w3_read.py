"""W3 read: the layout declaration leaves the existing inputs byte-identical, SignAvatars states conform, the declared rule's
arithmetic and categories, the rule gate, the pins, the merge and verdict plumbing, and the job's guards. No R2, no GPU,
no instrument: the pod's smoke runs those."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import path_read as R  # noqa: E402
import w3_read as W  # noqa: E402
from signtranslator.data import layout_adapter  # noqa: E402
from tests.test_path_read import MONOCULAR, SIGNAVATARS, TWO_VIEW, monocular_state, template_state, two_view_state  # noqa: E402

JOB = ROOT / "runpod/fleet/w3_read.sh"
OLD_EQUIVALENT = {TWO_VIEW: {MONOCULAR}}


def as_signavatars(state):
    """A monocular-path state whose finger channels carry W3's layout, as ``signavatars_state`` writes them."""
    channels = dict(state.channels)
    for name in ("left_hand", "right_hand"):
        c = channels[name]
        if c.valid.any():
            channels[name] = replace(c, coordinate_frame=SIGNAVATARS[0], convention=SIGNAVATARS[1], source_id="signavatars_how2sign_smplx")
    return replace(state, channels=channels)


def channel_bytes(state) -> dict:
    return {n: (c.values.tobytes(), c.valid.tobytes(), c.observed.tobytes(), c.confidence.tobytes(), c.labels, c.coordinate_frame, c.convention, c.units)
            for n, c in state.channels.items()}


# ---- (1) the layout declaration ---------------------------------------------------------------------------------------------

def test_the_declaration_adds_exactly_the_signavatars_finger_layout():
    assert layout_adapter.EQUIVALENT == {TWO_VIEW: {MONOCULAR, SIGNAVATARS}}
    from signtranslator.data_engineering import signavatars as SA
    assert SIGNAVATARS == (SA.FRAME, SA.CONVENTION)


@pytest.mark.parametrize("i", range(4))
def test_monocular_and_two_view_inputs_are_byte_identical_to_before(monkeypatch, i):
    """Conformed with the new declaration or the old one, a monocular clip and a two-view clip give the same channels
    byte for byte, and v1 receives the same input."""
    template = template_state()
    mono = monocular_state(i)
    two = two_view_state(i, "a" * 64)
    new = {k: layout_adapter.conform(s, template) for k, s in (("mono", mono), ("two", two))}
    monkeypatch.setattr(layout_adapter, "EQUIVALENT", OLD_EQUIVALENT)
    old = {k: layout_adapter.conform(s, template) for k, s in (("mono", mono), ("two", two))}
    for k in new:
        assert channel_bytes(new[k]) == channel_bytes(old[k])
        assert R.reader_input(new[k]).tobytes() == R.reader_input(old[k]).tobytes()


def test_a_signavatars_state_conforms_only_under_the_new_declaration(monkeypatch):
    template = template_state()
    sa = as_signavatars(monocular_state(1))
    done = layout_adapter.conform(sa, template)
    for name in ("body", "left_hand", "right_hand"):
        assert (done.channels[name].coordinate_frame, done.channels[name].convention) == TWO_VIEW
        np.testing.assert_array_equal(done.channels[name].values, sa.channels[name].values)
        np.testing.assert_array_equal(done.channels[name].valid, sa.channels[name].valid)
    assert done.channels["left_hand"].source_id == "signavatars_how2sign_smplx"
    monkeypatch.setattr(layout_adapter, "EQUIVALENT", OLD_EQUIVALENT)
    with pytest.raises(ValueError, match="no declared equivalence"):
        layout_adapter.conform(sa, template)


def test_sa_states_load_by_hash_conform_and_hold_the_two_view_layout(tmp_path):
    from evaluate_text_to_motion import at_rate
    template = template_state()
    records = [dict(sign=f"s{i}") for i in range(3)]
    refs = [at_rate(two_view_state(i, "a" * 64), W.FPS) for i in range(3)]
    index = dict(clips={})
    for i in (0, 2):                                         # clip 1 has no SignAvatars state: it is left out, listed nowhere
        state = as_signavatars(monocular_state(i))
        path = tmp_path / "real_signavatars" / f"s{i}.npz"
        path.parent.mkdir(exist_ok=True)
        index["clips"][f"s{i}"] = dict(states=dict(real_signavatars=state.save(path)))
    kept, states = W.sa_states(tmp_path, index, records, refs, template, "real_signavatars")
    assert kept == [0, 2]
    assert all(R.layout_of(s) == R.layout_of(refs[k]) for s, k in zip(states, kept))
    index["clips"]["s0"]["states"]["real_signavatars"] = "0" * 64
    with pytest.raises(ValueError, match="hash"):
        W.sa_states(tmp_path, index, records, refs, template, "real_signavatars")
    with pytest.raises(SystemExit, match="--wrist"):
        W.sa_states(tmp_path, dict(clips={"s2": index["clips"]["s2"]}), records, refs, template, "real_signavatars_wrist")


# ---- pins and the declared rule -----------------------------------------------------------------------------------------------

def test_the_signavatars_pins_are_this_d20s_500_and_pinned():
    pins = W.sa_pins()
    assert len(pins) == 500 and all(len(v) == 64 for v in pins.values())
    assert all(s.endswith("-rgb_front") for s in pins)
    assert hashlib.sha256(W.SA_PINS.read_bytes()).hexdigest() == W.SA_PINS_SHA


def test_a_full_read_needs_the_declared_non_draft_rule(tmp_path):
    rule = tmp_path / "rule.md"
    with pytest.raises(SystemExit, match="W3_DECLARED"):
        W.check_declared(None, rule=rule)
    with pytest.raises(SystemExit, match="does not exist"):
        W.check_declared("0" * 64, rule=rule)
    rule.write_text("# W3 read rule - DRAFT\n")
    with pytest.raises(SystemExit, match="draft"):
        W.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest(), rule=rule)
    rule.write_text("# W3 read rule (declared 2027-01-05, 10:00 UTC)\n")
    with pytest.raises(SystemExit, match="not the declared"):
        W.check_declared("0" * 64, rule=rule)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert W.check_declared(sha, rule=rule) == sha
    assert W.RULE == ROOT / "reports" / "w3_read_rule.md"
    assert (ROOT / "reports" / "w3_read_rule_DRAFT.md").exists()


# ---- the rule's arithmetic and categories --------------------------------------------------------------------------------------

def row(lo, hi, gap=(1., 2.), point=None):
    return dict(point=(lo + hi) / 2 if point is None else point, ci95=[lo, hi], ci983=[lo - .05, hi + .05], gap=dict(point=1.5, ci95=list(gap)))


@pytest.mark.parametrize("lo, hi, gap, want", [
    (.7, 1.1, (1., 2.), "two-view-like"),
    (2 / 3, .9, (1., 2.), "two-view-like"),
    (1.2, 1.5, (1., 2.), "two-view-like"),
    (-.3, .2, (1., 2.), "monocular-like"),
    (.1, 1 / 3, (1., 2.), "monocular-like"),
    (.3, .7, (1., 2.), "between"),
    (.4, .95, (1., 2.), "between"),
    (.5, 1.1, (1., 2.), "unresolved"),
    (-.1, .6, (1., 2.), "unresolved"),
    (.7, 1.1, (-.1, 2.), "unresolved"),          # the two-view minus monocular gap is not resolved
])
def test_the_declared_categories(lo, hi, gap, want):
    assert W.category(row(lo, hi, gap)) == want


def test_position_is_the_share_of_the_gap_with_paired_intervals():
    rng = np.random.default_rng(0)
    base = rng.normal(size=2000)
    draws = dict(low=(1., 1. + .1 * base), high=(3., 3. + .1 * base), form=(2.5, 2.5 + .1 * base))
    p = W.position(draws, "form", "low", "high")
    assert p["point"] == .75 and p["gap"]["point"] == 2.
    assert p["ci95"] == [.75, .75]                       # perfectly paired noise cancels
    assert p["form_minus_low"]["point"] == 1.5 and p["high_minus_form"]["point"] == .5
    assert W.category(p) == "two-view-like"


def test_metric_draws_and_positions_from_reads():
    reads = synthetic_reads(n=30)
    idx = np.random.default_rng(0).integers(0, 30, (200, 30))
    positions, points = W.positions_of(reads, idx)
    assert points["likelihood_minus_blank"]["blank"] == 0.
    lk = positions["marks_free"]["likelihood_minus_blank"]
    assert abs(lk["point"] - .8) < 1e-6                 # nearest_signavatars sits 0.8 of the way, by construction
    assert set(positions) == {"marks_free", "marked", "thumb", "calm_fingers"}


def verdict_of(cats: dict, marked=None, calm=None):
    def r(c):
        return dict(two=row(.7, 1.1), mono=row(-.2, .2), between=row(.3, .6), unresolved=row(-.1, 1.2))[c]
    positions = dict(marks_free={m: r(cats[m]) for m in W.METRICS}, marked={m: r((marked or cats)[m]) for m in W.METRICS})
    if calm:
        positions["calm_fingers"] = {m: r(calm[m]) for m in W.METRICS}
    return W.instrument_verdict(positions)


def test_the_instrument_category_needs_both_metrics():
    assert verdict_of(dict(bleu="two", likelihood_minus_blank="two"))["category"] == "two-view-like"
    v = verdict_of(dict(bleu="two", likelihood_minus_blank="between"))
    assert v["category"] == "unresolved" and not v["metrics_agree"]
    assert verdict_of(dict(bleu="mono", likelihood_minus_blank="mono"))["category"] == "monocular-like"


def test_the_calm_finger_control_marks_a_smoothness_sensitive_read():
    both = dict(bleu="two", likelihood_minus_blank="two")
    assert not verdict_of(both, calm=both)["smoothness_sensitive"]
    v = verdict_of(both, calm=dict(bleu="between", likelihood_minus_blank="two"))
    assert v["smoothness_sensitive"] and v["category"] == "two-view-like"
    route = W.leads(dict(v1=v))
    assert "W4" in route["route"] and "smoothness" in route["route"]


def test_what_each_category_of_v1_leads_to():
    for cats, decision, word in ((dict(bleu="two", likelihood_minus_blank="two"), "two-view-like", "W7"),
                                 (dict(bleu="mono", likelihood_minus_blank="mono"), "monocular-like", "generation"),
                                 (dict(bleu="between", likelihood_minus_blank="between"), "between", "W4"),
                                 (dict(bleu="two", likelihood_minus_blank="mono"), "unresolved", "W6")):
        out = W.leads(dict(v1=verdict_of(cats)))
        assert out["decision"] == decision and word in out["route"]
    assert W.leads({})["decision"] is None
    beside = W.leads(dict(v1=verdict_of(dict(bleu="two", likelihood_minus_blank="two")), parent=verdict_of(dict(bleu="mono", likelihood_minus_blank="mono")),
                          mirror=verdict_of(dict(bleu="mono", likelihood_minus_blank="mono"))))
    assert beside["beside"] == dict(parent="monocular-like", mirror="monocular-like") and len(beside["notes"]) == 2


# ---- merge and verdict plumbing ---------------------------------------------------------------------------------------------------

LEVELS = dict(real_two_view=1., nearest_two_view=1.1, real_monocular=.2, nearest_monocular=.3, nearest_signavatars=.3 + .8 * .8, real_signavatars=.7,
              real_signavatars_monocular_thumb=.75, real_signavatars_unsmoothed=.6, blank=0.)


def synthetic_reads(n=12, instrument="v1", declared=False):
    rng = np.random.default_rng(1)
    refs = [" ".join(f"w{j}x{i}" for j in range(8)) for i in range(n)]
    noise = rng.normal(scale=.05, size=n)
    reads = {}
    for name, level in LEVELS.items():
        keep = int(round(8 * level / 1.1))
        hyps = [" ".join(r.split()[:keep]) for r in refs]
        nll = np.stack([5. - level + noise, 6. + noise], 1)
        reads[name] = dict(form=name, instrument_name=instrument, declared_read=declared, list=dict(list="smoke:c02-train"), code_digest="d" * 64, environment=dict(gpu="x"),
                           instrument=dict(sha256="f" * 64), signs=[f"s{i}" for i in range(n)], groups=["c01", "c03", "c05"] * (n // 3), references=refs, hypotheses=hyps,
                           nll=nll.tolist(), seconds_over_reference=[1.] * n, valid_frame_share=[1.] * n, part_validity={p: [1.] * n for p in R.PARTS}, hands={})
    return reads


def test_merge_and_verdict_run_on_a_smoke(tmp_path):
    for instrument in ("v1", "parent", "mirror"):
        out = tmp_path / instrument
        out.mkdir()
        for name, read in synthetic_reads(instrument=instrument).items():
            (out / f"form-{name}.json").write_text(json.dumps(read))
        assert W.main(["merge", "--instrument", instrument, "--out-dir", str(out), "--output-file", str(tmp_path / f"report-{instrument}.json")]) == 0
        report = json.loads((tmp_path / f"report-{instrument}.json").read_text())
        assert report["verdict"] is None and report["smoke"] and report["clips"]["shared"] == 12
        assert report["verdict_if_declared"]["category"] in ("two-view-like", "monocular-like", "between", "unresolved")
        assert abs(report["positions"]["marks_free"]["likelihood_minus_blank"]["point"] - .8) < 1e-6
        with pytest.raises(SystemExit, match="exists"):
            W.main(["merge", "--instrument", instrument, "--out-dir", str(out), "--output-file", str(tmp_path / f"report-{instrument}.json")])
    files = [str(tmp_path / f"report-{n}.json") for n in ("v1", "parent", "mirror")]
    assert W.main(["verdict", "--reports", *files, "--output-file", str(tmp_path / "verdict.json")]) == 0
    verdict = json.loads((tmp_path / "verdict.json").read_text())
    assert verdict["leads"]["decision"] is None and set(verdict["instruments"]) == {"v1", "parent", "mirror"}
    assert W.main(["check", "--report", files[0]]) == 0


def test_merge_refuses_a_missing_form_or_another_instruments_form(tmp_path):
    reads = synthetic_reads()
    for name, read in reads.items():
        if name != "nearest_signavatars":
            (tmp_path / f"form-{name}.json").write_text(json.dumps(read))
    with pytest.raises(SystemExit, match="missing forms"):
        W.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path), "--output-file", str(tmp_path / "r.json")])
    (tmp_path / "form-nearest_signavatars.json").write_text(json.dumps(dict(reads["nearest_signavatars"], instrument_name="mirror")))
    with pytest.raises(SystemExit, match="not v1's"):
        W.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path), "--output-file", str(tmp_path / "r.json")])


def test_check_flags_a_declared_report_without_control_or_verdict(tmp_path):
    report = dict(report_only=True, declared_read=True, alerts=[], control=None, verdict=None)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(report))
    assert W.main(["check", "--report", str(path)]) == 3


def test_form_names_and_wrist():
    assert W.form_names("anchors", False) == list(W.ANCHORS)
    assert W.form_names("signavatars", False) == list(W.SA_FORMS)
    assert W.form_names("signavatars", True)[-1] == W.WRIST_FORM
    assert W.variants_wanted(False) == ("real_signavatars", "real_signavatars_monocular_thumb", "real_signavatars_unsmoothed")
    with pytest.raises(SystemExit, match="unknown"):
        W.form_names("real_signavatars,other", False)


# ---- the job ---------------------------------------------------------------------------------------------------------------------

def test_the_job_script_guards():
    text = JOB.read_text()
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    assert 'EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}' in text and "run inputs --expect-gpu" in text
    smoke_end, full = text.index('if [ "${SMOKE:-0}" = 1 ]'), text.index("W3_DECLARED is not set")
    assert smoke_end < full < text.index("run preflight") < text.index('run convert --sa-dir "$W/sa"')
    assert '--declared-sha "$W3_DECLARED"' in text
    assert "timeout -k 60" in text and "BUDGET_SECONDS" in text and "MIN_FREE_GB" in text and "df -Pk" in text
    assert 'rm -rf "$W/sa" "$W/smoke-sa"' in text
    assert all(f'--out-dir "{d}"' in text for d in ("$S", "$R")) and '--out-dir "$W/sa"' not in text
    assert "round20/w3-read" in text and W.PREFIX.endswith("round20/w3-read")
    for name in ("v1", "parent", "mirror"):
        assert name in text.split("INSTRUMENTS=${INSTRUMENTS:-")[1].split("}")[0]


def test_the_script_never_names_c20_the_reserve_or_test():
    """No string the code acts on names C20, the reserve or How2Sign test; only the module docstring says they are not read."""
    import ast
    tree = ast.parse((ROOT / "scripts" / "w3_read.py").read_text())
    doc = ast.get_docstring(tree, clean=False)
    strings = [n.value.lower() for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value != doc]
    import re
    for word in (r"\bc20\b", r"\breserve\b", "test_rgb", "how2sign-test", "val_rgb"):
        assert not any(re.search(word, text) for text in strings), word
