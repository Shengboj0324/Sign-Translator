"""RC0 candidate v2 (``configs/rc0/candidate_v2.json``): official + finger filter E (F) + the vocabulary's free fixes and
gated words with each added sign given its own time (V_t, ``timed_vocabulary.timed_frames``) + the meaning guard, the timed
vocabulary read's B+F+Vt form. Switched on only by the read's stored verdict pinned in code (``rc_translate.timed_switch``);
``--config rc0`` (translate's default) and ``--config rc0-candidate-v2`` otherwise fall back to the official configuration
with the meaning guard. Candidate v1 and the official configuration are unchanged. Uses the synthetic world of
tests/test_rc_translate.py and fixture verdicts in its DirectoryStore (no real verdict is read)."""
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

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_V2 = ROOT / "configs" / "rc0" / "candidate_v2.json"
#: the stored timed vocabulary verdict of 2026-12-24 and the read's plan, pinned in rc_translate
PINNED_VERDICT = "09c0d858f26a6bd4b19ae29f4818468ad966333d3baf93d88f8f672ee790f1d8"
PINNED_PLAN = "8073cf22f8749eeb5363ad11de4efa3efc13b220ad49c4e85752767c31c64668"
TIMED_KEY, PLAN_KEY = "t/timed-vocab-read/verdict.json", "t/timed-vocab-read/inputs/plan.json"
TEXT = "cut the onion in half"                    # V adds the gate's admitted "half": the timed form is longer


def committed():
    return json.loads(CANDIDATE_V2.read_text())


# ---- the committed configuration ------------------------------------------------------------------------------------

def test_the_committed_v2_is_official_plus_f_vt_and_the_guard_with_the_reads_pins():
    import scripts.timed_vocab_read as TV
    from signtranslator.generation import timed_vocabulary as TVL
    c, base, v1 = committed(), official(), json.loads(rc.CANDIDATE_V1.read_text())
    assert rc.config_errors(c) == [] and rc.component_code_errors(c) == [] and rc.base_errors(c) == []
    assert c["status"] == "candidate" and c["name"] == "rc0-candidate-v2" and not rc.is_official(c) and rc.is_timed(c)
    assert {k for k in c if c.get(k) != base.get(k)} == {"name", "description", "sources", "status", "finger_filter",
                                                         "vocabulary_gate", "meaning_guard", "timed_vocabulary", "switch"}
    # F, V's words and the guard are candidate v1's, as the read used them (its plan names candidate v1's words); no NMM
    assert all(c[k] == v1[k] for k in ("finger_filter", "vocabulary_gate", "meaning_guard")) and "nmm" not in c
    assert rc.canonical_sha256(c) == rc.CANDIDATE_V2_CONFIG_SHA256
    assert rc.CONFIG_ALIASES["rc0-candidate-v2"] == CANDIDATE_V2 == rc.CANDIDATE_V2   # rc0 is candidate v3 since 2026-12-25
    assert rc.CONFIG_ALIASES["rc0-candidate"] == rc.CANDIDATE_V1 and rc.CONFIG_ALIASES["rc0-official"] == rc.DEFAULT_CONFIG
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.load_config(CANDIDATE_V2)
    # the pins are the read's own constants
    assert rc.TIMED_VERDICT_KEY == f"{TV.PREFIX}/verdict.json" and rc.TIMED_VERDICT_KIND == f"{TV.PROBE}-verdict"
    assert rc.TIMED_RULE_SHA256 == hashlib.sha256((ROOT / "reports" / "timed_vocab_rule.md").read_bytes()).hexdigest()
    assert rc.TIMED_VERDICT_SHA256 == PINNED_VERDICT and rc.TIMED_PLAN_SHA256 == PINNED_PLAN
    assert rc.TIMED_PLAN_KEY == f"{TV.PREFIX}/inputs/plan.json" and rc.TIMED_DECISION == TV.DECISION
    assert c["timed_vocabulary"] == dict(rule="timed_vocabulary.timed_frames", module=rc.TIMED_MODULE,
                                         empty_density=TVL.EMPTY_DENSITY, read_plan=dict(key=rc.TIMED_PLAN_KEY, sha256=PINNED_PLAN))
    assert (ROOT / rc.TIMED_MODULE).exists()
    s = c["switch"]
    assert (s["verdict_key"], s["kind"], s["declared_rule_sha256"], s["base"], s["decision"]) == \
        (rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_KIND, rc.TIMED_RULE_SHA256, "official", ["B+F+Vt", "B"])
    # candidate v1 and the official configuration are unchanged
    assert rc.CANDIDATE_CONFIG_SHA256 == "6a1dcc804e8a9166a6edeca289ff5e4d14861833a23947b829be796fe48a0554" == rc.canonical_sha256(v1)
    assert rc.STACKED_VERDICT_SHA256 == "875f615f89f34b7da3cc478f073f3a4f44b0a38a8152fc77d1508e06fede1080"
    assert rc.OFFICIAL_CONFIG_SHA256 == rc.canonical_sha256(official())


def test_translate_defaults_to_rc0_and_the_official_stays_reachable_by_name():
    assert rc.parse_args(["x", "--out", "v.mp4"]).config == rc.RC0_ALIAS == "rc0"
    assert rc.parse_args(["translate", "x", "--out", "v.mp4", "--config", "rc0-official"]).config == "rc0-official"
    assert rc.parse_args(["verify"]).config == str(rc.DEFAULT_CONFIG)
    assert rc.parse_args(["build-bundle", "--out", "b.json"]).config == str(rc.DEFAULT_CONFIG)


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(status="official"), "status is candidate"),
    (lambda c: c["switch"].update(decision=["B+F+V", "B"]), "switch.decision"),
    (lambda c: c["switch"].pop("decision"), "switch: exactly"),
    (lambda c: c["switch"].update(base="v1"), "switch.base"),
    (lambda c: c["switch"].update(declared_rule_sha256="x"), "64 hex"),
    (lambda c: c.pop("timed_vocabulary"), "missing ['timed_vocabulary']"),
    (lambda c: c.pop("finger_filter"), "missing ['finger_filter']"),
    (lambda c: c.pop("vocabulary_gate"), "missing ['vocabulary_gate']"),
    (lambda c: c.update(nmm=json.loads(rc.CANDIDATE_V1.read_text())["nmm"]), "no NMM layer"),
    (lambda c: c.update(draw_consensus=dict(draws=[c["words"]["caches"]] * 3)), "draw consensus"),
    (lambda c: c["timed_vocabulary"].update(rule="other"), "timed_vocabulary: rule"),
    (lambda c: c["timed_vocabulary"].update(empty_density=0), "empty_density"),
    (lambda c: c["timed_vocabulary"].pop("read_plan"), "timed_vocabulary: exactly"),
    (lambda c: c["timed_vocabulary"]["read_plan"].update(sha256="0" * 63), "64 hex"),
    (lambda c: c["finger_filter"]["verdict"].update(base_arm="v1"), "base_arm"),
    (lambda c: c["vocabulary_gate"]["options"].update(digits=False), "go together"),
])
def test_v2_component_errors(change, message):
    c = committed()
    change(c)
    errors = rc.config_errors(c)
    assert errors and any(message in e for e in errors), errors


def test_a_timed_lever_without_the_timed_switch_is_refused_and_code_pins_are_checked():
    v1 = json.loads(rc.CANDIDATE_V1.read_text())
    v1["timed_vocabulary"] = committed()["timed_vocabulary"]
    assert any("needs that read's switch" in e for e in rc.config_errors(v1))
    for change, message in ((lambda c: c["switch"].update(verdict_key="elsewhere/verdict.json"), "TIMED_VERDICT_*"),
                            (lambda c: c["timed_vocabulary"].update(empty_density=1.3), "the code here is 1.2824"),
                            (lambda c: c["timed_vocabulary"]["read_plan"].update(sha256="0" * 64), "TIMED_PLAN_*")):
        c = committed()
        change(c)
        assert rc.config_errors(c) == [] and any(message in e for e in rc.component_code_errors(c)), message


# ---- the switch, the fallback and the form on the synthetic world ----------------------------------------------------

def verdict(tw, **change):
    """A fixture timed verdict that switches the world's v2 on, with ``change`` applied (None deletes)."""
    v = dict(kind=rc.TIMED_VERDICT_KIND, declared_rule_sha256=rc.TIMED_RULE_SHA256, void=False, adopted=True,
             decision=["B+F+Vt", "B"], plan_sha256=tw["plan_sha"], outcome="B+F+Vt passes",
             headline=dict(difference=dict(difference=SECRET)), primary=dict(likelihood_margin=SECRET))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


def read_plan(tw, **change):
    p = dict(kind="timed-vocab-read-plan", smoke=False, base="official", decision=["B+F+Vt", "B"], finger=[5.0, 4],
             candidate_sha256=rc.CANDIDATE_CONFIG_SHA256, nmm=False, meaning_guard=False,
             gates=dict(v1=dict(key=GATE_KEY, sha256=tw["gate_sha"]), v2=dict(key="g2", sha256="2" * 64)),
             timing=dict(rule="timed_vocabulary.timed_frames", empty_density=1.2824, stage2_model="0" * 64))
    p.update(change)
    return p


@pytest.fixture
def tw(cw, monkeypatch):  # noqa: F811
    """cw's world, with candidate v2 built from the committed v2's components on the world's official base (cw's fixture
    W2(b) verdict and gate: "half" admitted), a fixture read plan, and the aliases rc0 and rc0-candidate-v2 pointing at it."""
    plan = read_plan(dict(gate_sha=cw["gate_sha"]))
    plan_sha = put(cw["store"], PLAN_KEY, plan)
    c = copy.deepcopy(cw["candidate"])
    comp = committed()
    c.pop("nmm")
    c.update(name="rc0-candidate-v2-test", timed_vocabulary=copy.deepcopy(comp["timed_vocabulary"]),
             switch=dict(comp["switch"], verdict_key=TIMED_KEY))
    c["timed_vocabulary"]["read_plan"] = dict(key=PLAN_KEY, sha256=plan_sha)
    monkeypatch.setattr(rc, "TIMED_VERDICT_KEY", TIMED_KEY)
    monkeypatch.setattr(rc, "TIMED_PLAN_KEY", PLAN_KEY)
    monkeypatch.setattr(rc, "TIMED_PLAN_SHA256", plan_sha)
    monkeypatch.setattr(rc, "CANDIDATE_V2_CONFIG_SHA256", rc.canonical_sha256(c))
    path = write(cw["tmp"], c, "candidate_v2.json")
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v2": path, "rc0": path}))
    t = dict(cw, v2=c, v2path=path, plan_sha=plan_sha)
    t["pin"] = lambda sha: monkeypatch.setattr(rc, "TIMED_VERDICT_SHA256", sha)
    return t


def spec(tw):
    return f"dir:{tw['tmp'] / 'store'}"


def store_verdict(tw, payload):
    sha = put(tw["store"], TIMED_KEY, payload)
    tw["pin"](sha)
    return sha


def run(tw, text, name, *config):
    out = tw["tmp"] / name / "s.state.npz"
    rc.main(["translate", text, "--no-render", "--state-out", str(out), *config, *tw["ccommon"]])
    return out, json.loads(out.with_suffix(".json").read_text())


def load(path, rec):
    from signtranslator.pose.multichannel import MultichannelMotion
    return MultichannelMotion.load(path, expected_sha256=rec["state"]["sha256"])


def test_without_a_stored_verdict_rc0_falls_back_to_the_official_form_with_the_guard(tw, capsys):
    out, rec = run(tw, TEXT, "fallback")                                     # no --config: rc0
    printed = capsys.readouterr()
    err = printed.err
    reason = "no timed vocabulary verdict is stored"
    assert rec["form"] == f"official (FALLBACK: {reason})"
    assert printed.out.splitlines()[-1] == f"{out}\tmeaning: {rec['meaning_guard']['summary']}\tform: official (FALLBACK: {reason})"
    assert "rc0 (rc0-candidate-v2-test) is not switched on: no timed vocabulary verdict is stored" in err
    assert "the finger filter and the timed vocabulary fixes are off" in err
    assert rec["config"]["requested"] == "rc0" and rec["config"]["status"] == "official"
    assert rec["config"]["fallback"]["switch"]["on"] is False and "switch" not in rec["config"]
    assert not {"finger_filter", "nmm", "timed_vocabulary"} & set(rec) and rec["meaning_guard"]["version"] == "meaning-trace-v1"
    _, rec_official = run(tw, TEXT, "official", "--config", "rc0-official")
    assert rec["state"]["sha256"] == rec_official["state"]["sha256"] and rec["selection"]["entries"] == ["cut", "onion"]
    with pytest.raises(SystemExit, match="switched on only by the timed vocabulary read's verdict"):    # by path: refused
        run(tw, TEXT, "by-path", "--config", str(tw["v2path"]))
    with pytest.raises(SystemExit, match="--require-switch: .* is not switched on: no timed vocabulary verdict"):
        run(tw, TEXT, "req", "--config", "rc0-candidate-v2", "--require-switch")
    _, rec = run(tw, TEXT, "allowed", "--config", str(tw["v2path"]), "--allow-candidate")
    assert "not adopted by a declared read" in rec["warnings"][0] and "timed vocabulary read verdict does not" in rec["warnings"][0]


def test_every_way_the_stored_verdict_or_plan_can_fail_switches_it_off(tw, monkeypatch):
    cases = [(dict(void=True), "void"), (dict(void=None), "void"), (dict(adopted=False), "did not adopt"),
             (dict(adopted=None), "did not adopt"), (dict(adopted="yes"), "did not adopt"),
             (dict(decision=["B+F+V", "B"]), "decision"), (dict(decision=None), "decision"),
             (dict(kind="stacked-read-verdict"), "not the declared"), (dict(declared_rule_sha256="0" * 64), "not the declared"),
             (dict(plan_sha256="0" * 64), "another plan"), (dict(plan_sha256=None), "another plan")]
    for k, (change, reason) in enumerate(cases):
        store_verdict(tw, verdict(tw, **change))
        s = rc.timed_switch(rc.open_store(spec(tw), tw["tmp"] / f"w{k}"), tw["v2"], spec(tw))
        assert s["on"] is False and reason in s["reason"], (change, s)
        assert SECRET not in json.dumps(s)
    # the read's plan: each field the form depends on, moved, switches it off (the plan pinned in its place)
    store_verdict(tw, verdict(tw))
    for k, change in enumerate((dict(finger=[1.9, 1]), dict(nmm=True), dict(smoke=True), dict(base="v1"),
                                dict(candidate_sha256="0" * 64), dict(gates=dict(v1=dict(key=GATE_KEY, sha256="0" * 64))),
                                dict(timing=dict(rule="other", empty_density=1.2824)), dict(decision=["B", "B+F+Vt"]))):
        p = read_plan(tw, **change)
        sha = put(tw["store"], PLAN_KEY, p)
        monkeypatch.setattr(rc, "TIMED_PLAN_SHA256", sha)
        c = copy.deepcopy(tw["v2"])
        c["timed_vocabulary"]["read_plan"]["sha256"] = sha
        monkeypatch.setattr(rc, "CANDIDATE_V2_CONFIG_SHA256", rc.canonical_sha256(c))
        store_verdict(tw, verdict(dict(tw, plan_sha=sha)))
        s = rc.timed_switch(rc.open_store(spec(tw), tw["tmp"] / f"p{k}"), c, spec(tw))
        assert s["on"] is False and "is not this configuration's" in s["reason"], (change, s)
    # a plan whose bytes are not the pinned plan
    put(tw["store"], PLAN_KEY, read_plan(tw, note="edited"))
    s = rc.timed_switch(rc.open_store(spec(tw), tw["tmp"] / "pe"), c, spec(tw))
    assert s["on"] is False and "stored plan is not the one pinned" in s["reason"]


def test_pin_mutations_switch_it_off(tw, monkeypatch):
    store_verdict(tw, verdict(tw))
    store = rc.open_store(spec(tw), tw["tmp"] / "wp")
    assert rc.timed_switch(store, tw["v2"], spec(tw))["on"] is True
    # the verdict's SHA-256 pin: any other object is refused before a field is read
    monkeypatch.setattr(rc, "TIMED_VERDICT_SHA256", "0" * 64)
    s = rc.timed_switch(store, tw["v2"], spec(tw))
    assert s["on"] is False and "TIMED_VERDICT_SHA256" in s["reason"]
    tw["pin"](hashlib.sha256(tw["store"].get(TIMED_KEY)).hexdigest())
    # the configuration pin: an edited file is never switched on and is refused by its alias
    c = copy.deepcopy(tw["v2"])
    c["description"] += " (edited)"
    assert "CANDIDATE_V2_CONFIG_SHA256" in rc.timed_switch(store, c, spec(tw))["reason"]
    path = write(tw["tmp"], c, "edited_v2.json")
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, rc0=path))
    with pytest.raises(SystemExit, match=r"not the pinned candidate configuration \(CANDIDATE_V2_CONFIG_SHA256\)"):
        rc.load_switched("rc0", allow_candidate=False, store_factory=lambda: store, store_spec=spec(tw))
    # the verdict key, kind and rule pinned in code
    for name in ("TIMED_VERDICT_KEY", "TIMED_VERDICT_KIND", "TIMED_RULE_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(rc, name, "x")
            assert "pinned in code" in rc.timed_switch(store, tw["v2"], spec(tw))["reason"]
    # R2 only; a cached copy is never read; a void marker switches it off
    with monkeypatch.context() as m:
        m.setattr(rc, "SWITCH_STORES", ("r2",))
        assert "only from ['r2']" in rc.timed_switch(store, tw["v2"], spec(tw))["reason"]
    store.get(TIMED_KEY)
    store_verdict(tw, verdict(tw, void=True))
    assert "void" in rc.timed_switch(store, tw["v2"], spec(tw))["reason"]
    store_verdict(tw, verdict(tw))
    tw["store"].put(TIMED_KEY.rsplit("/", 1)[0] + "/void/draw201.json", b"{}")
    assert "void marker" in rc.timed_switch(store, tw["v2"], spec(tw))["reason"]


def test_switched_on_rc0_runs_v2_the_timed_reads_b_f_vt_form_bit_for_bit(tw, capsys):
    import scripts.stacked_read as S
    import scripts.timed_vocab_read as TV
    store_verdict(tw, verdict(tw))
    sid = f"round15-eval-{S.VARIANT}@predicted:0"
    out, rec = run(tw, TEXT, "v2", "--sample-id", sid)                         # no --config: rc0, switched on
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["form"] == "rc0-candidate-v2-test" and printed.out.splitlines()[-1].endswith("\tform: rc0-candidate-v2-test")
    assert rec["config"]["name"] == "rc0-candidate-v2-test" and rec["config"]["requested"] == "rc0"
    assert rec["config"]["switch"]["on"] is True and rec["config"]["switch"]["sha256"] == hashlib.sha256(tw["store"].get(TIMED_KEY)).hexdigest()
    assert "switched on by the timed vocabulary read verdict" in rec["warnings"][0] and "fallback" not in rec["config"]
    # V's words; the timed length longer than the official one; F recorded; the guard on (v1, V's selector); no NMM
    assert rec["selection"]["entries"] == ["cut", "onion", "half"] and "nmm" not in rec
    t = rec["timed_vocabulary"]
    assert t["words"] == rec["selection"]["entries"] and t["official"]["words"] == ["cut", "onion"]
    assert t["frames"] == rec["plan"]["frames"] == rec["state"]["frames"] > t["official"]["frames"] and t["added_frames"] > 0
    assert rec["plan"]["reference_seconds"] == round(t["frames"] / 24, 4) and t["checked_against"] == "timed_vocab_read.compose_at"
    assert rec["finger_filter"]["hz"] == 5.0 and rec["meaning_guard"]["version"] == "meaning-trace-v1"
    trace = json.loads(Path(rec["meaning_guard"]["trace_file"]["path"]).read_text())
    assert trace["selector"] == "official+contractions+digits+gated"
    # golden: the read's own compose_forms of B+F+Vt (its timing_record, its finger filter) from the same bundle and clips
    config, _ = rc.load_config(tw["v2path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    states, _ = rc.resolve_words(rec["selection"]["entries"], bundle, config, rc.open_store(spec(tw), tw["tmp"] / "work"),
                                 tw["tmp"] / "work", missing="generate", device="cpu")
    b, res = rc.read_views(bundle)
    timing = TV.timing_record(TEXT, res, b)
    assert TV.check_timing(timing) == [] and timing["forms"]["B+F+Vt"]["frames"] == t["frames"]
    forms, recs = TV.compose_forms(b, res, states, [dict(timing, text=TEXT, stratum="changed")],
                                   dict(base_options=["--core-margin", "0.1"], finger=[5.0, 4]), template=None)
    golden, mine = forms["B+F+Vt"][0], load(out, rec)
    assert np.array_equal(np.asarray(mine.timestamps), np.asarray(golden.timestamps)) and set(mine.channels) == set(golden.channels)
    for k, c in golden.channels.items():
        assert np.array_equal(mine.channels[k].values, c.values) and np.array_equal(mine.channels[k].valid, c.valid), k
    assert len(forms["B"][0].timestamps) == t["official"]["frames"]          # the official form keeps its length
    # the meaning guard's v2 is opt-in on the same configuration
    _, rec2 = run(tw, TEXT, "v2-guard2", "--meaning-guard", "v2", "--sample-id", sid)
    assert rec2["meaning_guard"]["version"] == "meaning-trace-v2" and rec2["config"]["name"] == "rc0-candidate-v2-test"
    assert rec2["state"]["sha256"] == rec["state"]["sha256"]                 # the guard reads the plan only


def test_same_words_keep_the_official_length_and_differ_only_in_the_fingers(tw):
    store_verdict(tw, verdict(tw))
    text = "cut the onion"                                                 # V adds nothing: frames F0, only F moves
    a, ra = run(tw, text, "o", "--config", "rc0-official", "--sample-id", "y")
    b, rb = run(tw, text, "v", "--config", "rc0-candidate-v2", "--sample-id", "y")
    assert ra["selection"]["entries"] == rb["selection"]["entries"] and rb["timed_vocabulary"]["same_words"] is True
    assert rb["timed_vocabulary"]["frames"] == rb["timed_vocabulary"]["official"]["frames"] == ra["plan"]["frames"]
    sa, sb = load(a, ra), load(b, rb)
    changed = {k for k in sa.channels if not np.array_equal(sa.channels[k].values, sb.channels[k].values)}
    assert changed and changed <= {"left_hand", "right_hand"}


def test_the_timed_composition_is_refused_when_it_differs_from_the_reads(tw, monkeypatch):
    import timed_vocab_read as TV                 # the module rc_translate imports (scripts/ on its path)
    store_verdict(tw, verdict(tw))
    real = TV.compose_at

    def shifted(*a, **k):                     # a new state (never in place: arrays may be shared with the clips)
        from dataclasses import replace
        state, fp = real(*a, **k)
        name, ch = next((n, c) for n, c in state.channels.items() if c.valid.any())
        values = np.array(ch.values, copy=True)
        values[tuple(np.argwhere(ch.valid)[0])] += 1e-3          # one valid point moved by a millimetre
        return replace(state, channels=dict(state.channels, **{name: replace(ch, values=values)})), fp
    monkeypatch.setattr(TV, "compose_at", shifted)
    with pytest.raises(SystemExit, match="differs from the timed read's"):
        run(tw, TEXT, "refused")
    assert not (tw["tmp"] / "refused" / "s.state.npz").exists()


def test_v1_candidate_behaviour_is_unchanged_beside_v2(tw, capsys):
    """The stacked switch still decides candidate v1 (no stacked verdict here: it falls back, with v1's message)."""
    store_verdict(tw, verdict(tw))
    _, rec = run(tw, TEXT, "v1", "--config", "rc0-candidate")
    err = capsys.readouterr().err
    assert "rc0-candidate (rc0-candidate-test) is not switched on: no stacked verdict is stored yet" in err
    assert "the finger filter, the vocabulary fixes and the NMM layer are off" in err
    assert rec["config"]["status"] == "official" and "timed_vocabulary" not in rec


def test_from_state_rerenders_offline_without_reading_r2_or_the_switch(tw, monkeypatch, capsys):
    """A plain re-render (``--from-state``) reads no store and no switch: with no R2 environment and every store opener
    failing, the default (rc0) re-renders with the official configuration and says so."""
    import os
    store_verdict(tw, verdict(tw))
    state, rec0 = run(tw, TEXT, "src")                                        # a v2 state, made with the world's store
    for k in [k for k in os.environ if k.startswith("R2_")]:
        monkeypatch.delenv(k)

    def no_store(*a, **k):
        raise AssertionError("a re-render must not open a store")
    import train_text_to_motion
    monkeypatch.setattr(rc, "open_store", no_store)
    monkeypatch.setattr(train_text_to_motion, "make_store", no_store)
    monkeypatch.setattr(rc, "timed_switch", no_store)
    monkeypatch.setattr(rc, "stacked_switch", no_store)
    check = dict(render_settings_sha256="1" * 64)
    monkeypatch.setattr(rc, "check_avatar", lambda config, blender: dict(check))

    def render(state_path, sha, out_dir, **k):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "avatar.mp4").write_bytes(b"mp4")
        return dict(check)
    monkeypatch.setattr(rc, "render", render)
    monkeypatch.setattr(rc, "render_summary", lambda v: dict(acceptance=True))
    video = tw["tmp"] / "rerender" / "v.mp4"
    capsys.readouterr()
    rc.main(["translate", "--from-state", str(state), "--out", str(video), "--work-dir", str(tw["tmp"] / "work")])
    rec = json.loads(video.with_suffix(".json").read_text())
    assert rec["mode"] == "from_state" and rec["source_state"]["sha256"] == rec0["state"]["sha256"]
    assert rec["config"]["name"] == tw["config"]["name"] and rec["config"]["status"] == "official"
    assert rec["config"]["path"] == str(tw["path"]) and "switch" not in rec["config"] and "fallback" not in rec["config"]
    assert rec["config"]["rerender"]["requested"] == "rc0" and rec["config"]["rerender"]["requested_name"] == "rc0-candidate-v2-test"
    assert rec["form"] == "stored state re-rendered (official avatar settings)" and "meaning_guard" not in rec
    assert capsys.readouterr().out.splitlines()[-1] == \
        f"{video}\tmeaning: not traced (--from-state)\tform: stored state re-rendered (official avatar settings)"
    with pytest.raises(SystemExit):
        rc.parse_args(["translate", "--from-state", str(state), "--out", str(video), "--require-switch"])
