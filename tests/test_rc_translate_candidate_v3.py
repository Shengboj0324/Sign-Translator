"""RC0 candidate v3 (``configs/rc0/candidate_v3.json``): candidate v2 (official + F + V_t + the meaning guard) with T*, the
timing floor and cap (``signtranslator/generation/timing_floor_cap.py``), in place of V_t's timing: the timing floor and cap
read's B+F+Vt* form. Switched on only when both stored verdicts pinned in code switch it on (``rc_translate.tstar_switch``:
the timed vocabulary read's, through candidate v2, and the T* read's); ``--config rc0`` (translate's default) and
``--config rc0-candidate-v3`` otherwise fall back to candidate v2 (timed verdict only) or to the official configuration with
the meaning guard, visibly. Uses the synthetic world of tests/test_rc_translate.py with tests/test_rc_translate_candidate_v2.py's
candidate v2 and fixture verdicts in its DirectoryStore (no real verdict is read)."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import scripts.rc_translate as rc
from tests.test_rc_translate import official, write, world  # noqa: F401  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401
from tests.test_rc_translate_candidate import GATE_KEY, SECRET, W2B_KEY, cw, put  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v2 import (TEXT, TIMED_KEY, load, store_verdict, tw,  # noqa: F401  (fixture)
                                                  verdict as timed_verdict)

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_V3 = ROOT / "configs" / "rc0" / "candidate_v3.json"
#: the stored timing floor and cap verdict of 2026-12-25 and the read's plan, pinned in rc_translate
PINNED_VERDICT = "2a86ab5669fe62e800573e7e5f936937a478f7bc496bfe5403c338b05a80ecfe"
PINNED_PLAN = "e7ee4358a3b02f134b9515808280158c327e82b11008614b85ad26f13edf71eb"
PINNED_RULE = "fcf1b18b2676d41db23f03d919ed7fe78fdc03d189b0c3d2130924cbd19b7b6a"
TSTAR_KEY, TPLAN_KEY = "t/timing-floor-cap-read/verdict.json", "t/timing-floor-cap-read/inputs/plan.json"


def committed():
    return json.loads(CANDIDATE_V3.read_text())


# ---- the committed configuration ------------------------------------------------------------------------------------

def test_the_committed_v3_is_v2_plus_tstar_with_the_reads_pins():
    import scripts.timing_floor_cap_read as TFC
    from signtranslator.generation import timing_floor_cap as TFL
    c, v2 = committed(), json.loads(rc.CANDIDATE_V2.read_text())
    assert rc.config_errors(c) == [] and rc.component_code_errors(c) == [] and rc.base_errors(c) == []
    assert rc.tstar_base_errors(c) == []
    assert c["status"] == "candidate" and c["name"] == "rc0-candidate-v3" and rc.is_timed(c) and rc.is_tstar(c)
    assert not rc.is_tstar(v2) and not rc.is_official(c)
    assert {k for k in set(c) | set(v2) if c.get(k) != v2.get(k)} == {"name", "description", "sources", "timing_floor_cap"}
    assert rc.canonical_sha256(c) == rc.CANDIDATE_V3_CONFIG_SHA256
    assert rc.CONFIG_ALIASES["rc0-candidate-v3"] == CANDIDATE_V3 == rc.CANDIDATE_V3    # rc0 names candidate v4 since 2026-12-26
    assert rc.CONFIG_ALIASES["rc0-candidate-v2"] == rc.CANDIDATE_V2 and rc.CONFIG_ALIASES["rc0-official"] == rc.DEFAULT_CONFIG
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.load_config(CANDIDATE_V3)
    # the pins are the read's own constants and the stored objects' hashes
    assert rc.TSTAR_VERDICT_KEY == f"{TFC.PREFIX}/verdict.json" and rc.TSTAR_VERDICT_KIND == f"{TFC.PROBE}-verdict"
    assert rc.TSTAR_PLAN_KEY == f"{TFC.PREFIX}/inputs/plan.json" and rc.TSTAR_DECISION == TFC.DECISION
    assert rc.TSTAR_RULE_SHA256 == PINNED_RULE == hashlib.sha256((ROOT / "reports" / "timing_floor_cap_rule.md").read_bytes()).hexdigest()
    assert rc.TSTAR_VERDICT_SHA256 == PINNED_VERDICT and rc.TSTAR_PLAN_SHA256 == PINNED_PLAN
    assert TFC.RC0_SHA256 == rc.CANDIDATE_V2_CONFIG_SHA256 and TFC.TIMED_VERDICT == (rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_SHA256)
    t = c["timing_floor_cap"]
    assert t == dict(rule="timing_floor_cap.star_frames", module=rc.TSTAR_MODULE,
                     constants=dict(cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION, single_fraction=TFL.SINGLE_FRACTION,
                                    core_margin=TFL.CORE_MARGIN),
                     base_candidate=dict(name="rc0-candidate-v2", sha256=rc.CANDIDATE_V2_CONFIG_SHA256),
                     read_plan=dict(key=rc.TSTAR_PLAN_KEY, sha256=PINNED_PLAN),
                     verdict=dict(key=rc.TSTAR_VERDICT_KEY, sha256=PINNED_VERDICT, kind=rc.TSTAR_VERDICT_KIND,
                                  declared_rule_sha256=PINNED_RULE, decision=["B+F+Vt*", "B+F+Vt"]))
    assert (t["constants"]["cap_ratio"], t["constants"]["floor_fraction"], t["constants"]["single_fraction"]) == (1.75, .365, 1.)
    assert (ROOT / rc.TSTAR_MODULE).exists() and c["composition"]["core_margin"] == TFL.CORE_MARGIN
    # the switch is candidate v2's (the timed verdict); candidate v2, v1 and the official configuration are unchanged
    assert c["switch"] == v2["switch"]
    assert rc.CANDIDATE_V2_CONFIG_SHA256 == "b142e5a446517d6e0359f2c2374f421d9546fa55536e18137cfe7c1c3b5d3772" == rc.canonical_sha256(v2)
    assert rc.TIMED_VERDICT_SHA256 == "09c0d858f26a6bd4b19ae29f4818468ad966333d3baf93d88f8f672ee790f1d8"
    assert rc.CANDIDATE_CONFIG_SHA256 == rc.canonical_sha256(json.loads(rc.CANDIDATE_V1.read_text()))
    assert rc.OFFICIAL_CONFIG_SHA256 == rc.canonical_sha256(official())


def test_translate_defaults_to_rc0_which_named_v3_until_v4():
    assert rc.parse_args(["x", "--out", "v.mp4"]).config == rc.RC0_ALIAS == "rc0"
    assert rc.config_path("rc0-candidate-v3") == rc.CANDIDATE_V3 and rc.config_path("rc0-candidate-v2") == rc.CANDIDATE_V2
    assert rc.config_path("rc0-candidate-v4") == rc.CANDIDATE_V4                                # rc0 from 2026-12-26
    assert rc.config_path("rc0-candidate-v5") == rc.CANDIDATE_V5                                # rc0 from 2026-12-29
    assert rc.config_path("rc0") == rc.RC0_TARGET == rc.CANDIDATE_V6                             # since 2026-12-30


@pytest.mark.parametrize("change, message", [
    (lambda c: c["timing_floor_cap"].pop("verdict"), "timing_floor_cap: exactly"),
    (lambda c: c["timing_floor_cap"].update(rule="timed_vocabulary.timed_frames"), "timing_floor_cap: rule"),
    (lambda c: c["timing_floor_cap"].update(module="elsewhere.py"), "timing_floor_cap: rule"),
    (lambda c: c["timing_floor_cap"]["constants"].pop("single_fraction"), "timing_floor_cap.constants"),
    (lambda c: c["timing_floor_cap"]["constants"].update(cap_ratio=0), "timing_floor_cap.constants"),
    (lambda c: c["timing_floor_cap"]["constants"].update(floor_fraction=True), "timing_floor_cap.constants"),
    (lambda c: c["timing_floor_cap"]["base_candidate"].update(sha256="x"), "64 hex"),
    (lambda c: c["timing_floor_cap"]["read_plan"].update(sha256="0" * 63), "64 hex"),
    (lambda c: c["timing_floor_cap"]["verdict"].update(sha256="0" * 63), "64 hex"),
    (lambda c: c["timing_floor_cap"]["verdict"].update(decision=["B+F+Vt", "B"]), "timing_floor_cap.verdict.decision"),
    (lambda c: c["timing_floor_cap"]["verdict"].pop("kind"), "timing_floor_cap.verdict: exactly"),
    (lambda c: c.pop("timed_vocabulary"), "missing ['timed_vocabulary']"),
    (lambda c: (c["switch"].update(kind="stacked-read-verdict")), "needs the timed vocabulary read's form and switch"),
])
def test_v3_component_errors(change, message):
    c = committed()
    change(c)
    errors = rc.config_errors(c)
    assert errors and any(message in e for e in errors), errors


@pytest.mark.parametrize("change, message", [
    (lambda c: c["timing_floor_cap"]["constants"].update(cap_ratio=2.0), "the code here is"),
    (lambda c: c["timing_floor_cap"]["constants"].update(floor_fraction=.5), "the code here is"),
    (lambda c: c["timing_floor_cap"]["constants"].update(single_fraction=.5), "the code here is"),
    (lambda c: c["timing_floor_cap"]["verdict"].update(sha256="0" * 64), "TSTAR_*"),
    (lambda c: c["timing_floor_cap"]["verdict"].update(key="elsewhere/verdict.json"), "TSTAR_*"),
    (lambda c: c["timing_floor_cap"]["verdict"].update(declared_rule_sha256="0" * 64), "TSTAR_*"),
    (lambda c: c["timing_floor_cap"]["read_plan"].update(sha256="0" * 64), "TSTAR_PLAN_*"),
    (lambda c: c["timing_floor_cap"]["base_candidate"].update(sha256="0" * 64), "CANDIDATE_V2_CONFIG_SHA256"),
    (lambda c: c["timing_floor_cap"]["base_candidate"].update(name="rc0-candidate"), "CANDIDATE_V2_CONFIG_SHA256"),
])
def test_v3_code_pin_mutations_refuse_the_configuration(change, message, tmp_path):
    c = committed()
    change(c)
    assert rc.config_errors(c) == [] and any(message in e for e in rc.component_code_errors(c)), rc.component_code_errors(c)
    with pytest.raises(SystemExit, match=message.replace("*", r"\*")):
        rc.load_config(write(tmp_path, c), allow_candidate=True)


def test_v3_must_be_v2_plus_tstar_only(tmp_path, monkeypatch):
    for change in (lambda c: c["finger_filter"].update(hz=1.9, order=1),
                   lambda c: c["meaning_guard"].update(on=False),
                   lambda c: c["timed_vocabulary"].update(empty_density=1.3),
                   lambda c: c["switch"].update(declared_rule_sha256="0" * 64)):
        c = committed()
        change(c)
        assert any("candidate v2 plus T* only" in e for e in rc.tstar_base_errors(c)), c
    # an edited candidate v2 file leaves candidate v3 without a base
    v2 = json.loads(rc.CANDIDATE_V2.read_text())
    v2["description"] += " (edited)"
    monkeypatch.setattr(rc, "CANDIDATE_V2", write(tmp_path, v2, "v2.json"))
    assert any("has no base" in e for e in rc.tstar_base_errors(committed()))


# ---- the switch, the fallback chain and the form on the synthetic world -----------------------------------------------

def tstar_verdict(t, **change):
    """A fixture T* verdict that switches the world's v3 on, with ``change`` applied (None deletes)."""
    v = dict(kind=rc.TSTAR_VERDICT_KIND, declared_rule_sha256=rc.TSTAR_RULE_SHA256, void=False, adopted=True,
             decision=["B+F+Vt*", "B+F+Vt"], plan_sha256=t["tplan_sha"], outcome="B+F+Vt* passes",
             headline=dict(difference=dict(difference=SECRET)), primary=dict(likelihood_margin=SECRET))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


def tstar_plan(t, **change):
    p = dict(kind="timing-floor-cap-read-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"],
             decision=["B+F+Vt*", "B+F+Vt"], forms=["B+F+Vt", "B+F+Vt*", "B+F+Vt+floor", "B+F+Vt+cap"], finger=[5.0, 4],
             rc0_sha256=rc.CANDIDATE_V2_CONFIG_SHA256, rc0_switch=[rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_SHA256],
             candidate_sha256=rc.CANDIDATE_CONFIG_SHA256, nmm=False, meaning_guard=False,
             gates=dict(v1=dict(key=GATE_KEY, sha256=t["gate_sha"]), v2=dict(key="g2", sha256="2" * 64)),
             timing=dict(rc0_rule="timed_vocabulary.timed_frames", rule="timing_floor_cap.star_frames", empty_density=1.2824,
                         cap_ratio=1.75, floor_fraction=.365, single_fraction=1., core_margin=.1, stage2_model="0" * 64))
    p.update(change)
    return p


@pytest.fixture
def t3(tw, monkeypatch):  # noqa: F811
    """tw's world with its candidate v2 switched on (a stored fixture timed verdict) as the pinned candidate v2, candidate v3
    built from it plus the committed v3's T* component, a fixture T* read plan, and the aliases rc0 and rc0-candidate-v3
    pointing at v3. ``install(payload)`` stores a T* verdict and re-pins everything that names its hash."""
    store_verdict(tw, timed_verdict(tw))
    monkeypatch.setattr(rc, "CANDIDATE_V2", tw["v2path"])
    monkeypatch.setattr(rc, "CANDIDATE_V2_NAME", tw["v2"]["name"])
    t = dict(tw)
    t["tplan_sha"] = put(tw["store"], TPLAN_KEY, tstar_plan(tw))
    monkeypatch.setattr(rc, "TSTAR_VERDICT_KEY", TSTAR_KEY)
    monkeypatch.setattr(rc, "TSTAR_PLAN_KEY", TPLAN_KEY)
    monkeypatch.setattr(rc, "TSTAR_PLAN_SHA256", t["tplan_sha"])
    v3 = copy.deepcopy(tw["v2"])
    v3.update(name="rc0-candidate-v3-test", timing_floor_cap=copy.deepcopy(committed()["timing_floor_cap"]))
    v3["timing_floor_cap"].update(base_candidate=dict(name=tw["v2"]["name"], sha256=rc.CANDIDATE_V2_CONFIG_SHA256),
                                  read_plan=dict(key=TPLAN_KEY, sha256=t["tplan_sha"]))
    path = tw["tmp"] / "candidate_v3.json"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v3": path, "rc0": path}))

    def install(payload, config=None):
        sha = put(tw["store"], TSTAR_KEY, payload)
        c = copy.deepcopy(config or v3)
        c["timing_floor_cap"]["verdict"].update(key=TSTAR_KEY, sha256=sha)
        monkeypatch.setattr(rc, "TSTAR_VERDICT_SHA256", sha)
        monkeypatch.setattr(rc, "CANDIDATE_V3_CONFIG_SHA256", rc.canonical_sha256(c))
        write(tw["tmp"], c, "candidate_v3.json")
        t["v3"] = c
        return c
    t.update(v3path=path, install=install)
    install(tstar_verdict(t))
    return t


def spec(t):
    return f"dir:{t['tmp'] / 'store'}"


def run(t, text, name, *config):
    out = t["tmp"] / name / "s.state.npz"
    rc.main(["translate", text, "--no-render", "--state-out", str(out), *config, *t["ccommon"]])
    return out, json.loads(out.with_suffix(".json").read_text())


def golden(t, rec, text, form):
    """The T* read's own composition (its timing_record and compose_forms, F from its plan) of ``form`` from the same
    bundle and clips."""
    import scripts.timing_floor_cap_read as TFC
    config, _ = rc.load_config(t["v3path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    b, res = rc.read_views(bundle)
    timing = TFC.timing_record(text, res, b)
    assert TFC.check_timing(timing) == []
    words = sorted(set(timing["words"]) | set(timing["official"]["words"]))
    states, _ = rc.resolve_words(words, bundle, config, rc.open_store(spec(t), t["tmp"] / "work"), t["tmp"] / "work",
                                 missing="generate", device="cpu")
    forms, recs = TFC.compose_forms(b, res, states, [dict(timing, text=text, stratum="changed")],
                                    dict(base_options=["--core-margin", "0.1"], finger=[5.0, 4]), template=None)
    return timing, forms[form][0], recs[form][0]


def same_state(a, b):
    return (np.array_equal(np.asarray(a.timestamps), np.asarray(b.timestamps)) and set(a.channels) == set(b.channels)
            and all(np.array_equal(a.channels[k].values, c.values) and np.array_equal(a.channels[k].valid, c.valid)
                    for k, c in b.channels.items()))


def test_switched_on_rc0_runs_v3_the_tstar_reads_form_bit_for_bit(t3, capsys):
    import scripts.stacked_read as S
    sid = f"round15-eval-{S.VARIANT}@predicted:0"
    out, rec = run(t3, TEXT, "v3", "--sample-id", sid)                        # no --config: rc0, both switches on
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["form"] == "rc0-candidate-v3-test" and printed.out.splitlines()[-1].endswith("\tform: rc0-candidate-v3-test")
    s = rec["config"]["switch"]
    assert rec["config"]["requested"] == "rc0" and s["on"] is True and s["timed"]["on"] is True and "fallback" not in rec["config"]
    assert s["sha256"] == hashlib.sha256(t3["store"].get(TSTAR_KEY)).hexdigest()
    assert s["timed"]["sha256"] == hashlib.sha256(t3["store"].get(TIMED_KEY)).hexdigest()
    assert "switched on by the timing floor and cap read and timed vocabulary read verdicts" in rec["warnings"][0]
    assert TIMED_KEY in rec["warnings"][0] and TSTAR_KEY in rec["warnings"][0]
    star, timed = rec["timing_floor_cap"], rec["timed_vocabulary"]
    assert rec["selection"]["entries"] == ["cut", "onion", "half"] == star["words"] == timed["words"] and "nmm" not in rec
    assert star["frames"] == rec["plan"]["frames"] == rec["state"]["frames"] and star["vt_frames"] == timed["frames"]
    assert star["checked_against"] == "timing_floor_cap_read.compose_at" and "replaced_by" in timed
    assert star["plan_cores"] == rec["plan"]["cores"] and all(c >= n for c, n in zip(star["plan_cores"], star["floor_needs"]))
    assert rec["finger_filter"]["hz"] == 5.0 and rec["meaning_guard"]["version"] == "meaning-trace-v1"
    timing, gold, grec = golden(t3, rec, TEXT, "B+F+Vt*")
    assert timing["frames"]["B+F+Vt*"] == star["frames"] and timing["frames"]["B+F+Vt"] == star["vt_frames"]
    assert same_state(load(out, rec), gold) and grec["cores"] == rec["plan"]["cores"]


def test_a_single_sign_is_floored_at_its_whole_core(t3):
    _, rec = run(t3, "onion", "single", "--config", "rc0-candidate-v3", "--sample-id", "y")
    star = rec["timing_floor_cap"]
    assert star["single_sign"] is True and star["words"] == ["onion"] and star["floor_needs"] == star["sign_cores"]
    assert star["plan_cores"][0] >= star["sign_cores"][0] and star["frames"] >= star["vt_frames"]
    _, rec2 = run(t3, "onion", "single-v2", "--config", "rc0-candidate-v2", "--sample-id", "y")
    assert rec2["state"]["frames"] == star["vt_frames"] and rec2["form"] == t3["v2"]["name"]
    if star["frames"] == star["vt_frames"]:                  # the floor did not bind: the two forms are the same state
        assert rec2["state"]["sha256"] == rec["state"]["sha256"]


def test_the_cap_binds_end_to_end_bit_for_bit(t3):
    """ "cut half": V adds the gate's "half" to the official CUT and V_t gives it 82 frames against the official 34; T* caps
    it at ceil(1.75 x 34) = 60 (the world's cores are short, so the floor does not bind)."""
    text = "cut half"
    out, rec = run(t3, text, "cap", "--sample-id", "y")
    star = rec["timing_floor_cap"]
    assert star["cap_binds"] and not star["floor_binds"] and star["changed"]
    assert (star["official_frames"], star["vt_frames"], star["cap_frames"], star["frames"]) == (34, 82, 60, 60) == \
        (34, 82, -(-7 * 34 // 4), rec["state"]["frames"])
    timing, gold, _ = golden(t3, rec, text, "B+F+Vt*")
    assert same_state(load(out, rec), gold)
    _, rec2 = run(t3, text, "cap-v2", "--config", "rc0-candidate-v2", "--sample-id", "y")
    assert rec2["state"]["frames"] == 82 == rec2["timed_vocabulary"]["frames"]


def test_the_floor_overrides_the_cap_end_to_end(t3, monkeypatch):
    """The world's cores are too short for the declared constants' floor to bind, so T*'s module is set (every constant and
    default the read's timing and its check read, consistently; the module constants, which the configuration's pin checks
    against, stay) to a cap at the official length and a floor of 1.5 times each
    sign's core: the floor then lengthens the capped form until each sign keeps that, and the state is still the
    read's own composition bit for bit."""
    from signtranslator.generation import timing_floor_cap as TFL
    monkeypatch.setattr(TFL.capped_frames, "__defaults__", (1.,))
    monkeypatch.setattr(TFL.star_frames, "__kwdefaults__", dict(ratio=1., fraction=1.5))
    monkeypatch.setattr(TFL.floored_frames, "__defaults__", (1.5, 1.5))
    monkeypatch.setattr(TFL.floor_needs, "__defaults__", (1.5, 1.5))
    text = "cut half"
    out, rec = run(t3, text, "floor", "--sample-id", "y")
    star = rec["timing_floor_cap"]
    assert star["cap_binds"] and star["floor_binds"] and star["vt_frames"] > star["frames"] > star["cap_frames"] == 34
    assert star["floor_needs"] == [-(-3 * c // 2) for c in star["sign_cores"]]
    assert all(c >= n for c, n in zip(rec["plan"]["cores"], star["floor_needs"]))
    timing, gold, _ = golden(t3, rec, text, "B+F+Vt*")
    assert timing["frames"]["B+F+Vt*"] == star["frames"] and same_state(load(out, rec), gold)


def test_without_the_tstar_verdict_rc0_falls_back_to_v2_visibly(t3, capsys):
    (t3["tmp"] / "store" / TSTAR_KEY).unlink()
    out, rec = run(t3, TEXT, "fallback-v2", "--sample-id", "y")                                   # rc0
    printed = capsys.readouterr()
    reason = "no timing floor and cap verdict is stored"
    v2name = t3["v2"]["name"]
    assert rec["form"] == f"{v2name} (FALLBACK: {reason})"
    assert printed.out.splitlines()[-1] == f"{out}\tmeaning: {rec['meaning_guard']['summary']}\tform: {v2name} (FALLBACK: {reason})"
    assert f"rc0 (rc0-candidate-v3-test) is not switched on: {reason}" in printed.err and "Falling back to RC0 candidate v2" in printed.err
    fb = rec["config"]["fallback"]
    assert fb["to"] == v2name and fb["path"] == str(t3["v2path"]) and fb["switch"]["on"] is False
    assert fb["switch"]["timed"]["on"] is True and rec["config"]["path"] == str(t3["v2path"])
    assert rec["config"]["name"] == v2name and rec["config"]["switch"]["on"] is True and "timing_floor_cap" not in rec
    assert rec["warnings"][0].startswith("fallback: ") and "switched on by the timed vocabulary read verdict" in rec["warnings"][1]
    _, rec_v2 = run(t3, TEXT, "v2", "--config", "rc0-candidate-v2", "--sample-id", "y")
    assert rec["state"]["sha256"] == rec_v2["state"]["sha256"] and rec["timed_vocabulary"]["checked_against"]
    with pytest.raises(SystemExit, match="--require-switch: .* is not switched on: no timing floor and cap verdict"):
        run(t3, TEXT, "req", "--require-switch")
    with pytest.raises(SystemExit, match="both the timed vocabulary read's and the timing floor and cap read's verdicts"):
        run(t3, TEXT, "by-path", "--config", str(t3["v3path"]))
    _, rec = run(t3, TEXT, "allowed", "--config", str(t3["v3path"]), "--allow-candidate")
    assert rec["config"]["name"] == "rc0-candidate-v3-test" and "not adopted by a declared read" in rec["warnings"][0]
    assert "verdicts do not switch it on" in rec["warnings"][0] and "fallback" not in rec["config"]


def test_without_the_timed_verdict_either_rc0_falls_back_to_the_official_form(t3, capsys):
    (t3["tmp"] / "store" / TIMED_KEY).unlink()
    out, rec = run(t3, TEXT, "fallback-official", "--sample-id", "y")
    err = capsys.readouterr().err
    reason = "the timed vocabulary switch (candidate v2's) is off: no timed vocabulary verdict is stored"
    assert rec["form"] == f"official (FALLBACK: {reason})"
    assert "the finger filter, the timed vocabulary fixes and the timing floor and cap are off" in err
    fb = rec["config"]["fallback"]
    assert fb["to"] == "official" and rec["config"]["status"] == "official" and "switch" not in rec["config"]
    assert fb["switch"]["timed"]["on"] is False and fb["switch"]["sha256"] is None
    assert not {"finger_filter", "timed_vocabulary", "timing_floor_cap"} & set(rec) and rec["meaning_guard"]["version"] == "meaning-trace-v1"
    _, rec_official = run(t3, TEXT, "official", "--config", "rc0-official", "--sample-id", "y")
    assert rec["state"]["sha256"] == rec_official["state"]["sha256"] and rec["selection"]["entries"] == ["cut", "onion"]
    with pytest.raises(SystemExit, match="--require-switch"):
        run(t3, TEXT, "req", "--config", "rc0-candidate-v3", "--require-switch")
    # the timed verdict back, the T* verdict void: the chain stops at v2
    store_verdict(t3, timed_verdict(t3))
    t3["install"](tstar_verdict(t3, void=True))
    _, rec = run(t3, TEXT, "back-to-v2")
    assert rec["config"]["fallback"]["to"] == t3["v2"]["name"] and "void" in rec["form"]


def test_every_way_the_tstar_verdict_or_plan_can_fail_switches_it_off(t3, monkeypatch):
    cases = [(dict(void=True), "void"), (dict(void=None), "void"), (dict(adopted=False), "did not adopt"),
             (dict(adopted=None), "did not adopt"), (dict(adopted=1), "did not adopt"),
             (dict(decision=["B+F+Vt", "B"]), "decision"), (dict(decision=None), "decision"),
             (dict(kind="timed-vocab-read-verdict"), "not the declared"), (dict(declared_rule_sha256="0" * 64), "not the declared"),
             (dict(plan_sha256="0" * 64), "another plan"), (dict(plan_sha256=None), "another plan")]
    for k, (change, reason) in enumerate(cases):
        c = t3["install"](tstar_verdict(t3, **change))
        s = rc.tstar_switch(rc.open_store(spec(t3), t3["tmp"] / f"w{k}"), c, spec(t3))
        assert s["on"] is False and reason in s["reason"] and s["timed"]["on"] is True, (change, s)
        assert SECRET not in json.dumps(s)
    # the read's plan: each field the form depends on, moved, switches it off (the plan pinned in its place)
    for k, change in enumerate((dict(finger=[1.9, 1]), dict(nmm=True), dict(smoke=True), dict(base="v1"),
                                dict(rc0_sha256="0" * 64), dict(rc0_switch=[rc.TIMED_VERDICT_KEY, "0" * 64]),
                                dict(candidate_sha256="0" * 64), dict(gates=dict(v1=dict(key=GATE_KEY, sha256="0" * 64))),
                                dict(base_options=["--core-margin", "0.2"]), dict(base_options=[]),
                                dict(decision=["B+F+Vt", "B+F+Vt*"]),
                                *(dict(timing=dict(tstar_plan(t3)["timing"], **{f: x})) for f, x in
                                  (("rule", "other"), ("rc0_rule", "other"), ("cap_ratio", 2.), ("floor_fraction", .5),
                                   ("single_fraction", .365), ("core_margin", .2), ("empty_density", 1.3))))):
        sha = put(t3["store"], TPLAN_KEY, tstar_plan(t3, **change))
        monkeypatch.setattr(rc, "TSTAR_PLAN_SHA256", sha)
        v3 = copy.deepcopy(t3["v3"])
        v3["timing_floor_cap"]["read_plan"]["sha256"] = sha
        c = t3["install"](tstar_verdict(dict(t3, tplan_sha=sha)), v3)
        s = rc.tstar_switch(rc.open_store(spec(t3), t3["tmp"] / f"p{k}"), c, spec(t3))
        assert s["on"] is False and "is not this configuration's" in s["reason"], (change, s)
    # a plan whose bytes are not the pinned plan
    put(t3["store"], TPLAN_KEY, tstar_plan(t3, note="edited"))
    s = rc.tstar_switch(rc.open_store(spec(t3), t3["tmp"] / "pe"), c, spec(t3))
    assert s["on"] is False and "stored plan is not the one pinned" in s["reason"]


def test_tstar_pin_mutations_switch_it_off(t3, monkeypatch):
    store = rc.open_store(spec(t3), t3["tmp"] / "wp")
    assert rc.tstar_switch(store, t3["v3"], spec(t3))["on"] is True
    # the verdict's SHA-256 pin in code: any other object is refused before a field is read
    with monkeypatch.context() as m:
        m.setattr(rc, "TSTAR_VERDICT_SHA256", "0" * 64)
        assert "pinned in code" in rc.tstar_switch(store, t3["v3"], spec(t3))["reason"]
    # a different stored object under the key (the configuration's pin unchanged)
    put(t3["store"], TSTAR_KEY, tstar_verdict(t3, note="another object"))
    assert "TSTAR_VERDICT_SHA256" in rc.tstar_switch(store, t3["v3"], spec(t3))["reason"]
    t3["install"](tstar_verdict(t3))
    # the configuration pin: an edited file is never switched on and is refused by its alias
    c = copy.deepcopy(t3["v3"])
    c["description"] += " (edited)"
    assert "CANDIDATE_V3_CONFIG_SHA256" in rc.tstar_switch(store, c, spec(t3))["reason"]
    path = write(t3["tmp"], c, "edited_v3.json")
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, rc0=path))
    with pytest.raises(SystemExit, match=r"not the pinned candidate configuration \(CANDIDATE_V3_CONFIG_SHA256\)"):
        rc.load_switched("rc0", allow_candidate=False, store_factory=lambda: store, store_spec=spec(t3))
    # the verdict key, kind and rule pinned in code
    for name in ("TSTAR_VERDICT_KEY", "TSTAR_VERDICT_KIND", "TSTAR_RULE_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(rc, name, "x")
            assert "pinned in code" in rc.tstar_switch(store, t3["v3"], spec(t3))["reason"]
    # candidate v2 moved under it: its pin fails, so the timed switch (and v3) is off
    with monkeypatch.context() as m:
        m.setattr(rc, "CANDIDATE_V2_CONFIG_SHA256", "0" * 64)
        s = rc.tstar_switch(store, t3["v3"], spec(t3))
        assert s["on"] is False and "candidate v2" in s["reason"]
    # R2 only; a cached copy is never read; a void marker switches it off
    with monkeypatch.context() as m:
        m.setattr(rc, "SWITCH_STORES", ("r2",))
        assert "only from ['r2']" in rc.tstar_switch(store, t3["v3"], spec(t3))["reason"]
    store.get(TSTAR_KEY)                                   # a cached copy now exists; the store's object changes under it
    t3["install"](tstar_verdict(t3, void=True))
    assert "void" in rc.tstar_switch(store, t3["v3"], spec(t3))["reason"]
    t3["install"](tstar_verdict(t3))
    t3["store"].put(TSTAR_KEY.rsplit("/", 1)[0] + "/void/draw201.json", b"{}")
    assert "void marker" in rc.tstar_switch(store, t3["v3"], spec(t3))["reason"]


def test_the_tstar_composition_is_refused_when_it_differs_from_the_reads(t3, monkeypatch):
    import timing_floor_cap_read as TFC          # the module rc_translate imports (scripts/ on its path)
    real = TFC.compose_at

    def shifted(*a, **k):
        from dataclasses import replace
        state, fp = real(*a, **k)
        name, ch = next((n, c) for n, c in state.channels.items() if c.valid.any())
        values = np.array(ch.values, copy=True)
        values[tuple(np.argwhere(ch.valid)[0])] += 1e-3
        return replace(state, channels=dict(state.channels, **{name: replace(ch, values=values)})), fp
    monkeypatch.setattr(TFC, "compose_at", shifted)
    with pytest.raises(SystemExit, match="differs from the timing floor and cap read's"):
        run(t3, TEXT, "refused")
    assert not (t3["tmp"] / "refused" / "s.state.npz").exists()
    monkeypatch.setattr(TFC, "compose_at", lambda *a, **k: (lambda s, fp: (s, dict(fp, cores=[c + 1 for c in fp["cores"]])))(*real(*a, **k)))
    with pytest.raises(SystemExit, match="cores are not the read's"):
        run(t3, TEXT, "refused-cores")


def test_star_form_refuses_a_timing_the_reads_check_rejects(t3, monkeypatch):
    import timing_floor_cap_read as TFC
    monkeypatch.setattr(TFC, "check_timing", lambda rec: ["B+F+Vt*: a core below its floor"])
    with pytest.raises(SystemExit, match="timing check fails on this sentence: B\\+F\\+Vt\\*: a core below its floor"):
        run(t3, TEXT, "bad-timing")
    monkeypatch.setattr(TFC, "check_timing", lambda rec: [])
    real = TFC.timing_record
    monkeypatch.setattr(TFC, "timing_record", lambda *a: dict(real(*a), frames=dict(real(*a)["frames"], **{"B+F+Vt": 1})))
    with pytest.raises(SystemExit, match="V_t frames 1 are not the timed form's"):
        run(t3, TEXT, "bad-vt")
    with pytest.raises(SystemExit, match="needs the timed form"):
        rc.star_form({}, TEXT, dict(entries=[]), None)


def test_v1_and_v2_are_unchanged_beside_v3(t3, capsys):
    _, rec = run(t3, TEXT, "v1", "--config", "rc0-candidate")
    assert "rc0-candidate (rc0-candidate-test) is not switched on: no stacked verdict is stored yet" in capsys.readouterr().err
    assert rec["config"]["status"] == "official" and rec["form"].startswith("official (FALLBACK: ")
    _, rec = run(t3, TEXT, "v2", "--config", "rc0-candidate-v2", "--require-switch")
    assert rec["form"] == t3["v2"]["name"] and "timing_floor_cap" not in rec
    assert rec["timed_vocabulary"]["checked_against"] == "timed_vocab_read.compose_at"


def test_star_compose_check_refuses_a_core_below_its_floor(t3):
    """``star_compose_check`` directly: the read's own state and cores pass; the same state with a floor one frame above
    a plan core is refused (the floor check, independent of the bit-for-bit comparison)."""
    import scripts.stacked_read as S
    sid = f"round15-eval-{S.VARIANT}@predicted:0"
    text = "cut half"
    out, rec = run(t3, text, "floor-check", "--sample-id", sid)
    config, _ = rc.load_config(t3["v3path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    plan = rc.plan_text(bundle, text)
    star = rc.star_form(bundle, text, plan, rc.timed_form(bundle, text, plan))
    states, _ = rc.resolve_words(plan["entries"], bundle, config, rc.open_store(spec(t3), t3["tmp"] / "work"),
                                 t3["tmp"] / "work", missing="generate", device="cpu")
    state, frame_plan, _ = rc.compose(bundle, config, plan, states, text, sample_id=sid, frames=star["frames"])
    rc.star_compose_check(bundle, config, states, star, state, frame_plan, sample_id=sid)          # passes
    raised = dict(star, floor_needs=[c + 1 if k == 0 else n for k, (c, n) in enumerate(zip(star["plan_cores"], star["floor_needs"]))])
    with pytest.raises(SystemExit, match="one is below its floor"):
        rc.star_compose_check(bundle, config, states, raised, state, frame_plan, sample_id=sid)
    moved = dict(star, plan_cores=[c + 1 for c in star["plan_cores"]])
    with pytest.raises(SystemExit, match="cores are not the read's"):
        rc.star_compose_check(bundle, config, states, moved, state, frame_plan, sample_id=sid)


def test_from_state_rerenders_v3_offline_without_reading_r2_or_either_switch(t3, monkeypatch, capsys):
    """A plain re-render (``--from-state``) of a v3 state reads no store and neither switch: with no R2 environment and
    every store opener and switch failing, the default (rc0, candidate v3) re-renders with the official configuration."""
    import os
    state, rec0 = run(t3, TEXT, "src")                                        # a v3 state, made with the world's store
    assert rec0["form"] == "rc0-candidate-v3-test"
    for k in [k for k in os.environ if k.startswith("R2_")]:
        monkeypatch.delenv(k)

    def no_store(*a, **k):
        raise AssertionError("a re-render must not open a store or read a switch")
    import train_text_to_motion
    for name in ("open_store", "timed_switch", "tstar_switch", "stacked_switch", "config_switch"):
        monkeypatch.setattr(rc, name, no_store)
    monkeypatch.setattr(train_text_to_motion, "make_store", no_store)
    check = dict(render_settings_sha256="1" * 64)
    monkeypatch.setattr(rc, "check_avatar", lambda config, blender: dict(check))

    def render(state_path, sha, out_dir, **k):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "avatar.mp4").write_bytes(b"mp4")
        return dict(check)
    monkeypatch.setattr(rc, "render", render)
    monkeypatch.setattr(rc, "render_summary", lambda v: dict(acceptance=True))
    video = t3["tmp"] / "rerender" / "v.mp4"
    capsys.readouterr()
    rc.main(["translate", "--from-state", str(state), "--out", str(video), "--work-dir", str(t3["tmp"] / "work")])
    rec = json.loads(video.with_suffix(".json").read_text())
    assert rec["mode"] == "from_state" and rec["source_state"]["sha256"] == rec0["state"]["sha256"]
    assert rec["config"]["status"] == "official" and "switch" not in rec["config"] and "fallback" not in rec["config"]
    assert rec["config"]["rerender"]["requested"] == "rc0" and rec["config"]["rerender"]["requested_name"] == "rc0-candidate-v3-test"
    assert rec["form"] == "stored state re-rendered (official avatar settings)" and "timing_floor_cap" not in rec
    assert capsys.readouterr().out.splitlines()[-1].endswith("\tform: stored state re-rendered (official avatar settings)")


def test_the_reproduction_check_pins_its_stored_smoke_objects():
    import scripts.rc0_candidate_v3_check as C
    report = json.loads((ROOT / "reports" / "rc0_candidate_v3_reproduction.json").read_text())
    for pin, stored in ((C.SMOKE_ENTRIES, report["smoke_entries"]), (C.SMOKE_DRAW, report["smoke_draw"])):
        assert isinstance(pin, tuple) and rc._sha(pin[1]) and dict(key=pin[0], sha256=pin[1]) == stored
    assert report["passed"] is True
