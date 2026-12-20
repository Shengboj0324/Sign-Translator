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
from signtranslator.eval import s0_metrics as M  # noqa: E402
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
    assert W.RULE.exists() and b"DRAFT" not in W.RULE.read_bytes().upper()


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
    (.7, 1.1, (-2., -.3), "two-view-like"),      # a negative gap (the mirror's) is resolved too: the share works both ways
    (-.2, .3, (-2., -.3), "monocular-like"),
    (.3, .7, (-2., -.3), "between"),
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
    assert positions["marks_free"]["likelihood_minus_still"]["report_only"] is True
    assert points["likelihood_minus_still"]["nearest_two_view"] == round(1.1 - .05, 5)


def test_the_likelihood_margin_is_positive_when_the_form_beats_blank():
    """Pinned sign: NLL under blank minus NLL under the form, so a form that makes the reference likelier is positive."""
    reads = synthetic_reads(n=12)
    idx = np.random.default_rng(0).integers(0, 12, (50, 12))
    draws = W.metric_draws(reads, idx)
    assert draws["likelihood_minus_blank"]["real_two_view"][0] == pytest.approx(1.)
    assert draws["likelihood_minus_blank"]["real_monocular"][0] == pytest.approx(.2)
    assert draws["likelihood_minus_blank"]["blank"][0] == 0.


def test_the_bonferroni_interval_is_wider_and_at_98_3():
    assert W.BONFERRONI == pytest.approx(1 - .05 / 3)
    rng = np.random.default_rng(3)
    draws = dict(low=(0., rng.normal(0, .3, 4000)), high=(1., 1 + rng.normal(0, .3, 4000)), form=(.5, .5 + rng.normal(0, .3, 4000)))
    p = W.position(draws, "form", "low", "high")
    assert p["ci983"][0] < p["ci95"][0] and p["ci983"][1] > p["ci95"][1]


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
    assert verdict_of(both, calm=dict(bleu="two", likelihood_minus_blank="between"))["smoothness_sensitive"]      # likelihood alone counts too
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
              real_signavatars_monocular_thumb=.75, real_signavatars_unsmoothed=.6, blank=0., still_two_view=.05, still_monocular=.04, still_signavatars=.03)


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


# ---- review fixes: the read's guards and controls --------------------------------------------------------------------------------

def test_the_main_form_is_the_smoothed_stream_and_nearest_fill_is_v0_nearest_fill(tmp_path, monkeypatch):
    from evaluate_text_to_motion import at_rate
    assert W.VARIANTS["real_signavatars"] == dict(stream="smplx", thumb="signavatars", wrist=False)
    assert W.VARIANTS["real_signavatars_unsmoothed"]["stream"] == "unsmooth_smplx"
    template = template_state()
    records = [dict(sign="s0")]
    refs = [at_rate(two_view_state(0, "a" * 64), W.FPS)]
    index = dict(clips=dict(s0=dict(states={})))
    for k, variant in enumerate(("real_signavatars", "real_signavatars_unsmoothed")):
        state = as_signavatars(monocular_state(k))
        path = tmp_path / variant / "s0.npz"
        path.parent.mkdir()
        index["clips"]["s0"]["states"][variant] = state.save(path)
    calls = []
    monkeypatch.setattr(W.T, "cap_form", lambda mode, state, tokenizer: calls.append(mode) or state)
    main = W.build_sa_form("real_signavatars", tmp_path, index, records, refs, template, None)[1][0]
    for name in ("nearest_signavatars", "still_signavatars"):
        _, states, masks = W.build_sa_form(name, tmp_path, index, records, refs, template, None)
        np.testing.assert_array_equal(masks[0].channels["right_hand"].values, main.channels["right_hand"].values)
    assert calls == ["v0_nearest_fill", "v0_nearest_fill"]
    unsmoothed = W.build_sa_form("real_signavatars_unsmoothed", tmp_path, index, records, refs, template, None)[1][0]
    assert not np.array_equal(unsmoothed.channels["right_hand"].values, main.channels["right_hand"].values)


def test_signavatars_states_are_resampled_to_24_fps(tmp_path):
    from evaluate_text_to_motion import at_rate
    template = template_state()
    state = as_signavatars(monocular_state(0, frames=30))
    state = replace(state, timestamps=np.arange(30) / 30.)                   # a 30 fps clip
    path = tmp_path / "real_signavatars" / "s0.npz"
    path.parent.mkdir()
    index = dict(clips=dict(s0=dict(states=dict(real_signavatars=state.save(path)))))
    refs = [at_rate(two_view_state(0, "a" * 64), W.FPS)]
    _, states = W.sa_states(tmp_path, index, [dict(sign="s0")], refs, template, "real_signavatars")
    np.testing.assert_allclose(np.diff(states[0].timestamps), 1 / 24., atol=1e-9)


def test_the_signavatars_layout_is_accepted_only_on_the_hands():
    template = template_state()
    sa = as_signavatars(monocular_state(1))
    body = sa.channels["body"]
    bad = replace(sa, channels=dict(sa.channels, body=replace(body, coordinate_frame=SIGNAVATARS[0], convention=SIGNAVATARS[1])))
    with pytest.raises(ValueError, match="body: layout"):
        layout_adapter.conform(bad, template)
    assert layout_adapter.ONLY_ON == {SIGNAVATARS: frozenset({"left_hand", "right_hand"})}


def stored_like(read: dict, changed: int | None = None) -> dict:
    hyps = list(read["hypotheses"])
    if changed is not None:
        hyps[changed] = "a changed hypothesis"
    return dict(read, hypotheses=hyps)


def canary_report_of(reads: dict) -> dict:
    forms = {name: dict(hypotheses=reads[mine]["hypotheses"], per_clip=dict(nll=[row[0] for row in reads[mine]["nll"]])) for name, mine in (("real", "real_two_view"), ("blank", "blank"))}
    return dict(signs=reads["real_two_view"]["signs"], references=reads["real_two_view"]["references"], forms=forms)


def test_v1_control_is_exact_and_every_miss_counts(monkeypatch):
    reads = synthetic_reads(n=12)
    for name, form in (("real", "real_two_view"), ("blank", "blank")):          # the canary's values for these synthetic clips
        monkeypatch.setitem(W.P.CANARY, name, M.bleu_ci_fast(reads[form]["hypotheses"], reads[form]["references"])[0])
    names = ("real_two_view", "blank", "nearest_two_view", "nearest_monocular", "real_monocular", "still_two_view")
    stored = {n: stored_like(reads[n]) for n in names}
    stored["tok_v1_v0_nearest_fill"] = stored_like(reads["nearest_two_view"])
    rows, misses = W.control_rows("v1", reads, stored, canary_report_of(reads))
    assert misses == [] and "nearest_two_view~tok_v1_v0_nearest_fill" in rows
    for name in (*names, "tok_v1_v0_nearest_fill"):
        broken = dict(stored, **{name: stored_like(stored[name], changed=0)})
        broken[name]["hypotheses"] = ["x"] * 12                                # far below the identical-hypotheses limit
        _, misses = W.control_rows("v1", reads, broken, canary_report_of(reads))
        assert any(m.startswith(name if name != "tok_v1_v0_nearest_fill" else "nearest_two_view~") for m in misses), name
    shuffled = dict(stored, real_monocular=dict(stored["real_monocular"], signs=stored["real_monocular"]["signs"][::-1], references=stored["real_monocular"]["references"][::-1],
                                                 hypotheses=stored["real_monocular"]["hypotheses"][::-1], nll=stored["real_monocular"]["nll"][::-1]))
    assert W.control_rows("v1", reads, shuffled, canary_report_of(reads))[1] == []      # aligned clip by clip


def test_parent_control_is_exact():
    reads = synthetic_reads(n=12, instrument="parent")
    stored = {n: stored_like(reads[n]) for n in W.PARENT_CONTROL}
    assert W.control_rows("parent", reads, stored)[1] == []
    stored["still_two_view"]["nll"] = [[v + 1 for v in row] for row in stored["still_two_view"]["nll"]]
    assert any(m.startswith("still_two_view") for m in W.control_rows("parent", reads, stored)[1])


def test_no_signavatars_form_without_a_passed_control(tmp_path):
    W.require_control(True, list(W.ANCHORS), tmp_path, "v1")                 # anchors need none
    W.require_control(False, ["real_signavatars"], tmp_path, "v1")           # a smoke needs none
    with pytest.raises(SystemExit, match="no passed control"):
        W.require_control(True, ["real_signavatars"], tmp_path, "v1")


def test_every_form_reads_every_clip_on_a_declared_read():
    W.check_every_clip("x", [0, 1], [{}, {}], True)
    W.check_every_clip("x", [0], [{}, {}], False)
    with pytest.raises(SystemExit, match="every form reads every clip"):
        W.check_every_clip("x", [0], [{}, {}], True)


def test_preflight_refuses_after_a_void(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    W.check_voids(store, "v/void", "d" * 64)
    store.put(f"v/void/mirror-{'d' * 64}.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        W.check_voids(store, "v/void", "d" * 64)


def test_conversion_holds_each_member_to_its_pin(tmp_path):
    import pickle as pk
    import torch
    frames = 4
    payload = dict(left_valid=torch.ones(frames, dtype=torch.bool), right_valid=torch.ones(frames, dtype=torch.bool), total_valid_index=np.arange(frames, dtype=np.int64),
                   smplx=np.zeros((frames, 182), np.float32), unsmooth_smplx=np.zeros((frames, 169), np.float32), focal=np.ones((frames, 2)), princpt=np.ones((frames, 2)), height=720, width=1280)
    raw = pk.dumps(payload, protocol=4)
    sha = hashlib.sha256(raw).hexdigest()
    assert W.member_clip(raw, "s", dict(s=sha), True).sha256 == sha
    with pytest.raises(ValueError, match="hash"):
        W.member_clip(raw, "s", dict(s="0" * 64), True)
    with pytest.raises(SystemExit, match="no pinned"):
        W.member_clip(raw, "s", {}, True)
    assert W.member_clip(raw, "s", {}, False).sha256 == sha                    # a smoke's train clips are not pinned


def test_merge_of_a_declared_read_needs_its_control(tmp_path):
    for name, read in synthetic_reads(declared=True).items():
        (tmp_path / f"form-{name}.json").write_text(json.dumps(read))
    with pytest.raises(SystemExit, match="no passed control"):
        W.main(["merge", "--instrument", "v1", "--out-dir", str(tmp_path), "--output-file", str(tmp_path / "r.json")])


def test_a_void_parent_or_mirror_leaves_v1s_verdict_standing():
    v1 = verdict_of(dict(bleu="two", likelihood_minus_blank="two"))
    out = W.leads(dict(v1=v1), void=["parent"])
    assert out["decision"] == "two-view-like" and out["beside"] == dict(parent="void") and out["void"] == ["parent"]
    assert W.leads(dict(v1=v1), void=["v1"])["decision"] is None


def test_verdict_takes_void_instruments(tmp_path):
    report = json.loads(json.dumps(dict(instrument_name="v1", code_digest="d", declared_read=False, verdict=None, alerts=[], points={})))
    (tmp_path / "r.json").write_text(json.dumps(report))
    assert W.main(["verdict", "--reports", str(tmp_path / "r.json"), "--void", "parent", "mirror", "--output-file", str(tmp_path / "v.json")]) == 0
    assert json.loads((tmp_path / "v.json").read_text())["void"] == ["parent", "mirror"]
    with pytest.raises(SystemExit, match="--void"):
        W.main(["verdict", "--reports", str(tmp_path / "r.json"), "--void", "v1", "--output-file", str(tmp_path / "w.json")])


def test_the_conversion_summary_holds_hashes_and_counts_only(tmp_path):
    index = dict(declared_read=False, list=dict(list="smoke"), code_digest="d", model_sha256=W.SMPLX_SHA, variants=["real_signavatars"], lost=[],
                 clips=dict(s0=dict(member_sha256="a" * 64, monocular_sha256="b" * 64, states=dict(real_signavatars="c" * 64),
                                    reports=dict(real_signavatars=dict(frames=10, rows=10, left_flag_frames=9, stream="smplx", wrist=False)))))
    (tmp_path / "index.json").write_text(json.dumps(index))
    assert W.main(["conversion-summary", "--sa-dir", str(tmp_path), "--output-file", str(tmp_path / "out" / "conversion.json")]) == 0
    out = json.loads((tmp_path / "out" / "conversion.json").read_text())
    assert out["clips"]["s0"]["counts"] == dict(real_signavatars=dict(frames=10, rows=10, left_flag_frames=9)) and out["local_states_uploaded"] is False


# ---- the job, run with stand-ins for python, uv and timeout ----------------------------------------------------------------------

STUB = """#!/bin/bash
echo "$*" >> "$STUB_LOG"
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
    calls = [line for line in log.read_text().splitlines()]
    return done.returncode, calls, done.stdout


def d20_calls(calls):
    return [c for c in calls if "smoke-" not in c and "--smoke-train" not in c]


def test_job_smoke_only(tmp_path):
    status, calls, out = run_job(tmp_path, SMOKE="1")
    assert status == 0 and "W3-READ-DONE 0" in out
    assert not [c for c in d20_calls(calls) if c.split()[1] in ("read", "control", "preflight", "convert", "merge")]


def test_job_refuses_d20_without_the_declared_rule(tmp_path):
    status, calls, _ = run_job(tmp_path)
    assert status == 1 and not any("preflight" in c for c in calls)


def test_job_reads_v1_first_and_all_three(tmp_path):
    status, calls, _ = run_job(tmp_path, W3_DECLARED="x")
    assert status == 0
    reads = [c for c in d20_calls(calls) if " read --instrument" in f" {c}"]
    order = [c.split("--instrument ")[1].split()[0] for c in reads]
    assert order == ["v1", "v1", "parent", "parent", "mirror", "mirror"]
    assert any("conversion-summary" in c for c in calls)


def test_job_stops_after_a_void_v1_control(tmp_path):
    status, calls, out = run_job(tmp_path, W3_DECLARED="x", VOID_V1="1")
    assert status == 3 and "W3-READ-DONE 3" in out
    d20 = d20_calls(calls)
    assert not any("--forms signavatars" in c for c in d20)
    assert not any(c.split()[1] == "verdict" for c in d20)


def test_job_keeps_v1s_verdict_after_a_void_parent_control(tmp_path):
    status, calls, out = run_job(tmp_path, W3_DECLARED="x", VOID_PARENT="1")
    assert status == 3
    d20 = d20_calls(calls)
    assert any("read --instrument v1 --forms signavatars" in c for c in d20)
    assert not any("read --instrument parent --forms signavatars" in c for c in d20)
    assert any("read --instrument mirror --forms signavatars" in c for c in d20)
    verdict = [c for c in d20 if c.split()[1] == "verdict"]
    assert len(verdict) == 1 and "--void parent" in verdict[0] and "report-parent.json" not in verdict[0]
    assert any(c.split()[1] == "upload" and "/d20" in c for c in d20)


def test_job_reports_a_failed_mirror_and_keeps_the_verdict(tmp_path):
    status, calls, _ = run_job(tmp_path, W3_DECLARED="x", FAIL_MIRROR="1")
    assert status == 1
    assert any(c.split()[1] == "verdict" for c in d20_calls(calls))


# ---- second pass ------------------------------------------------------------------------------------------------------------------

def test_a_stored_form_with_extra_or_missing_clips_is_a_miss_not_a_crash():
    reads = synthetic_reads(n=12, instrument="parent")
    stored = {n: stored_like(reads[n]) for n in W.PARENT_CONTROL}
    extra = dict(stored["blank"], signs=stored["blank"]["signs"] + ["s99"], references=stored["blank"]["references"] + ["x"],
                 hypotheses=stored["blank"]["hypotheses"] + ["x"], nll=stored["blank"]["nll"] + [[1., 1.]])
    missing = {k: v[:-1] if isinstance(v, list) and len(v) == 12 else v for k, v in stored["real_two_view"].items()}
    rows, misses = W.control_rows("parent", reads, dict(stored, blank=extra, real_two_view=missing))
    assert any(m.startswith("blank") and "other clips" in m for m in misses)
    assert any(m.startswith("real_two_view") and "other clips" in m for m in misses)
    duplicated = dict(stored["still_two_view"], signs=stored["still_two_view"]["signs"][:-1] + stored["still_two_view"]["signs"][:1])
    assert any(m.startswith("still_two_view") for m in W.control_rows("parent", reads, dict(stored, still_two_view=duplicated))[1])


def test_a_reordered_stored_form_is_compared_on_its_own_reference_column_only():
    reads = synthetic_reads(n=12, instrument="parent")
    stored = {n: stored_like(reads[n]) for n in W.PARENT_CONTROL}
    form = stored["blank"]
    order = list(range(12))[::-1]
    reordered = dict(form, signs=[form["signs"][i] for i in order], references=[form["references"][i] for i in order], hypotheses=[form["hypotheses"][i] for i in order],
                     nll=[[form["nll"][i][0], form["nll"][i][1] + 5.] for i in order])        # candidate columns drawn by row position differ
    row = W.aligned_same_read(reads["blank"], reordered)
    assert row["reordered"] and row["misses"] == [] and row["nll_columns"] == 1
    same = W.aligned_same_read(reads["blank"], form)
    assert not same["reordered"] and same["nll_columns"] == 2
    wrong = dict(reordered, nll=[[r[0] + 1., r[1]] for r in reordered["nll"]])                  # column 0 still decides
    assert "NLL" in W.aligned_same_read(reads["blank"], wrong)["misses"]


def test_a_v1_canary_miss_voids(monkeypatch):
    reads = synthetic_reads(n=12)
    for name, form in (("real", "real_two_view"), ("blank", "blank")):
        monkeypatch.setitem(W.P.CANARY, name, M.bleu_ci_fast(reads[form]["hypotheses"], reads[form]["references"])[0])
    stored = {n: stored_like(reads[n]) for n in ("real_two_view", "blank", "nearest_two_view", "nearest_monocular", "real_monocular", "still_two_view")}
    stored["tok_v1_v0_nearest_fill"] = stored_like(reads["nearest_two_view"])
    canary = canary_report_of(reads)
    canary["forms"]["real"]["hypotheses"] = ["x"] * 12
    rows, misses = W.control_rows("v1", reads, stored, canary)
    assert any(m.startswith("canary real") for m in misses)
    monkeypatch.setitem(W.P.CANARY, "real", 0.)
    assert any("canary real BLEU" in m for m in W.control_rows("v1", reads, stored, canary_report_of(reads))[1])


def test_each_signavatars_form_takes_the_signavatars_still():
    for name in ("real_signavatars", "nearest_signavatars", "real_signavatars_monocular_thumb", "real_signavatars_unsmoothed", "real_signavatars_wrist"):
        assert W.still_of(name) == "still_signavatars"
    assert W.still_of("real_two_view") == W.still_of("nearest_two_view") == "still_two_view"
    assert W.still_of("real_monocular") == W.still_of("nearest_monocular") == "still_monocular"
    assert W.still_of("blank") is None and W.still_of("still_signavatars") is None
    reads = synthetic_reads(n=12)
    draws = W.metric_draws(reads, np.random.default_rng(0).integers(0, 12, (20, 12)))
    assert draws["likelihood_minus_still"]["nearest_signavatars"][0] == pytest.approx(LEVELS["nearest_signavatars"] - LEVELS["still_signavatars"])
    assert "still_signavatars" not in draws["likelihood_minus_still"]


def test_the_verdict_lists_failed_instruments_beside_void_ones(tmp_path):
    report = dict(instrument_name="v1", code_digest="d", declared_read=False, verdict=None, alerts=[], points={})
    (tmp_path / "r.json").write_text(json.dumps(report))
    assert W.main(["verdict", "--reports", str(tmp_path / "r.json"), "--void", "parent", "--failed", "mirror", "--output-file", str(tmp_path / "v.json")]) == 0
    out = json.loads((tmp_path / "v.json").read_text())
    assert out["void"] == ["parent"] and out["failed"] == ["mirror"]
    with pytest.raises(SystemExit, match="each named once"):
        W.main(["verdict", "--reports", str(tmp_path / "r.json"), "--void", "parent", "--failed", "parent", "--output-file", str(tmp_path / "w.json")])
    v1 = verdict_of(dict(bleu="two", likelihood_minus_blank="two"))
    led = W.leads(dict(v1=v1), void=["parent"], failed=["mirror"])
    assert led["beside"] == dict(parent="void", mirror="failed") and led["decision"] == "two-view-like"


def test_job_refuses_any_order_but_v1_first(tmp_path):
    status, calls, out = run_job(tmp_path, W3_DECLARED="x", INSTRUMENTS="parent v1 mirror")
    assert status == 1 and "v1 must read first" in out and calls == []


def test_job_names_a_failed_mirror_in_the_verdict(tmp_path):
    status, calls, _ = run_job(tmp_path, W3_DECLARED="x", FAIL_MIRROR="1")
    verdict = [c for c in d20_calls(calls) if c.split()[1] == "verdict"]
    assert status == 1 and len(verdict) == 1 and "--failed mirror" in verdict[0]
