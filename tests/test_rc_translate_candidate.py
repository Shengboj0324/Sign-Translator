"""RC0 candidate v1 (``configs/rc0/candidate_v1.json``): official + finger filter E (F) + the vocabulary's free fixes and
gated words (V) + the meaning guard + the NMM layer, switched on only by a stored, non-void stacked verdict that adopts F
and V (``rc_translate.stacked_switch``); ``--config rc0-candidate`` otherwise falls back to the official configuration
with a message. The official configuration and its pin are unchanged, and every request prints and records its meaning
trace summary. Uses tests/test_rc_translate.py's synthetic world and a local DirectoryStore holding fixture verdicts
(no real verdict is read)."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import scripts.rc_translate as rc
from tests.test_rc_translate import OFFICIAL, official, write, world  # noqa: F401  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "configs" / "rc0" / "candidate_v1.json"
SECRET = "SCORE-NEVER-PRINTED-9.876"           # a score field in the fixture verdict: must never surface
W2B_KEY, GATE_KEY, STACKED_KEY = "v/w2b-fingers/verdict.json", "v/vocab-gate/gate.json", "v/stacked-read/verdict.json"


def committed():
    return json.loads(CANDIDATE.read_text())


# ---- the committed configuration -------------------------------------------------------------------------------------

def test_the_official_configuration_and_its_pin_are_unchanged():
    assert rc.OFFICIAL_CONFIG_SHA256 == "96aecc9e8179b40bbb9361da9d70571053f2ebea8c50f15b7db9d3e927ce8f42"
    assert rc.canonical_sha256(official()) == rc.OFFICIAL_CONFIG_SHA256
    assert not set(rc.COMPONENTS) & set(official()) and rc.CONFIG_ALIASES["rc0-official"] == OFFICIAL
    config, _ = rc.load_config(rc.config_path("rc0-official"))
    assert rc.is_official(config)


def test_the_committed_candidate_is_official_plus_its_components_with_provenance():
    c, base = committed(), official()
    assert rc.config_errors(c) == [] and rc.component_code_errors(c) == [] and rc.base_errors(c) == []
    assert c["status"] == "candidate" and c["name"] == "rc0-candidate-v1" and not rc.is_official(c)
    assert {k for k in c if c.get(k) != base.get(k)} == {"name", "description", "sources", "status", *rc.COMPONENTS}
    assert rc.CONFIG_ALIASES["rc0-candidate"] == CANDIDATE == rc.CANDIDATE_V1
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.load_config(CANDIDATE)
    # each component names the stored object it comes from, by the keys and rule hashes the stacked read uses
    import scripts.stacked_read as S
    import scripts.vocab_gate as G
    import scripts.w2b_finger_read as W2B
    assert rc.FINGER_FILTERS == W2B.FILTERS and (c["finger_filter"]["hz"], c["finger_filter"]["order"]) == W2B.FILTERS["E"]
    v = c["finger_filter"]["verdict"]
    assert v["key"] == S.W2B_VERDICT and v["declared_rule_sha256"] == S.W2B_RULE_SHA and v["kind"] == f"{W2B.PROBE}-verdict"
    assert v["adopted"] == "E" and v["base_arm"] == "official" and rc._sha(v["sha256"])
    g = c["vocabulary_gate"]
    assert g["key"] == G.GATE_KEY and g["kind"] == G.PROBE and rc._sha(g["sha256"]) and rc._sha(g["admitted_sha256"])
    assert g["options"] == dict(contractions=True, digits=True, gated_words=True, spelling=False)
    s = c["switch"]
    assert s["verdict_key"] == f"{S.PREFIX}/verdict.json" and s["kind"] == f"{S.PROBE}-verdict"
    assert s["declared_rule_sha256"] == hashlib.sha256((ROOT / "reports" / "stacked_read_rule.md").read_bytes()).hexdigest()
    assert s["base"] == "official" and s["requires_levers"] == ["F", "V"] and list(rc.CANDIDATE_LEVERS) == list(S.LEVERS)
    for levers in (["F"], ["V"], ["F", "V"], ["V", "F", "C"]):
        assert rc.form_of(levers) == S.form_name(levers)
    from signtranslator.planning.meaning_trace import VERSION
    assert c["meaning_guard"]["on"] is True and c["meaning_guard"]["version"] == VERSION
    assert c["nmm"]["on"] is True and {k: c["nmm"][k] for k in ("version", "parameters_sha256")} == rc.nmm_settings()


@pytest.mark.parametrize("change, message", [
    (lambda c: c.update(status="official"), "status is candidate"),
    (lambda c: c.pop("switch"), "need a switch"),
    (lambda c: c["switch"].update(requires_levers=["F"]), "unswitched ['vocabulary_gate']"),
    (lambda c: c["switch"].update(requires_levers=["V", "F"]), "order"),
    (lambda c: c["switch"].update(requires_levers=["F", "C", "V"]), "requires_levers"),
    (lambda c: c["switch"].update(base="v1"), "switch.base"),
    (lambda c: c["switch"].update(declared_rule_sha256="x"), "switch.declared_rule_sha256: 64 hex"),
    (lambda c: c.pop("finger_filter"), "missing ['finger_filter']"),
    (lambda c: c["finger_filter"].update(hz=1.9), "adopted filter"),
    (lambda c: c["finger_filter"]["verdict"].update(adopted="W"), "adopted filter"),
    (lambda c: c["finger_filter"]["verdict"].update(base_arm="v1"), "base_arm"),
    (lambda c: c["finger_filter"]["verdict"].update(sha256="0" * 63), "64 hex"),
    (lambda c: c["vocabulary_gate"]["options"].update(spelling=True), "spelling false"),
    (lambda c: c["vocabulary_gate"]["options"].update(digits=False), "go together"),
    (lambda c: c["meaning_guard"].update(on="yes"), "a boolean"),
    (lambda c: c["meaning_guard"].update(merged="6dd8e6f"), "40-hex"),
    (lambda c: c["nmm"].pop("report"), "nmm: exactly"),
    (lambda c: c.update(draw_consensus=dict(draws=[c["words"]["caches"]] * 3)), "draw consensus"),
])
def test_component_errors(change, message):
    c = committed()
    change(c)
    errors = rc.config_errors(c)
    assert errors and any(message in e for e in errors), errors


def test_a_component_version_or_a_base_pin_that_moved_refuses(tmp_path):
    c = committed()
    c["nmm"]["parameters_sha256"] = "0" * 64
    assert rc.config_errors(c) == [] and "nmm" in rc.component_code_errors(c)[0]
    c = committed()
    c["meaning_guard"]["version"] = "meaning-trace-v0"
    assert rc.component_code_errors(c)
    c = committed()
    c["composition"]["core_margin"] = 0.
    assert rc.config_errors(c) == [] and "composition" in rc.base_errors(c)[0]
    with pytest.raises(SystemExit, match="keep every official pin"):
        rc.load_config(write(tmp_path, c), allow_candidate=True)


def test_kept_token_spans_give_a_contraction_part_its_source_token():
    from signtranslator.grammar.nmm_layer import kept_token_spans
    rows = [dict(tokens=["i"], entry=None, kind="stop"), dict(tokens=["don't"], entry="do", kind="exact", via="contraction"),
            dict(tokens=[], entry="not", kind="exact", via="contraction"), dict(tokens=["go"], entry="go", kind="exact")]
    assert kept_token_spans(rows) == [("do", 1, 1), ("not", 1, 1), ("go", 2, 2)]
    official_rows = [dict(tokens=["cut"], entry="cut", kind="exact"), dict(tokens=["the"], entry=None, kind="stop"),
                     dict(tokens=["red", "onion"], entry="onion", kind="fallback")]
    assert kept_token_spans(official_rows) == [("cut", 0, 0), ("onion", 2, 3)]
    with pytest.raises(ValueError, match="without a source token"):
        kept_token_spans([dict(tokens=[], entry="not", kind="exact")])


# ---- the switch and the fallback on the synthetic world ---------------------------------------------------------------

def put(store, key, payload):
    raw = json.dumps(payload, sort_keys=True).encode()
    store.put(key, raw)
    return hashlib.sha256(raw).hexdigest()


def stacked(cw, **change):
    """A fixture stacked verdict that switches the world's candidate on, with ``change`` applied (None deletes)."""
    v = dict(kind="stacked-read-verdict", declared_rule_sha256=committed()["switch"]["declared_rule_sha256"], void=False,
             base="official", levers=["F", "V"], stacked="B+F+V", adopted="B+F+V", rc0_form="B+F+V",
             sources=dict(w2b=dict(key=W2B_KEY, sha256=cw["w2b_sha"]), gate=dict(key=GATE_KEY, sha256=cw["gate_sha"])),
             headline=dict(difference=dict(mean=SECRET)), primary=dict(likelihood_margin=SECRET))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


@pytest.fixture
def cw(world, monkeypatch):  # noqa: F811
    """The world's official configuration as the pinned one, a candidate built from the committed candidate's components
    with fixture W2(b) and gate verdicts in the world's DirectoryStore ("half" admitted by the gate: outside the world's
    vocabulary), and the aliases pointing at both."""
    store = world["store"]
    w2b = dict(kind="w2b-finger-read-verdict", declared_rule_sha256=committed()["finger_filter"]["verdict"]["declared_rule_sha256"],
               void=False, adopted="E", base_arm="official", passed=dict(E=SECRET))
    admitted = {"half": 0.62}
    gate = dict(kind="vocab-gate", smoke=False, void=False, spelling_allowed=False, admitted=admitted,
                admitted_sha256=rc.canonical_sha256(admitted), fix_targets=["cut", "onion"], draw=200, samples=16)
    w2b_sha, gate_sha = put(store, W2B_KEY, w2b), put(store, GATE_KEY, gate)
    c = copy.deepcopy(world["config"])
    comp = committed()
    c.update({k: copy.deepcopy(comp[k]) for k in rc.COMPONENTS}, name="rc0-candidate-test", status="candidate")
    c["finger_filter"]["verdict"].update(key=W2B_KEY, sha256=w2b_sha)
    c["vocabulary_gate"].update(key=GATE_KEY, sha256=gate_sha, admitted_sha256=gate["admitted_sha256"])
    c["switch"]["verdict_key"] = STACKED_KEY
    path = write(world["tmp"], c, "candidate_v1.json")
    monkeypatch.setattr(rc, "DEFAULT_CONFIG", world["path"])
    monkeypatch.setattr(rc, "CONFIG_ALIASES", {"rc0-official": world["path"], "rc0-candidate": path})
    common = world["common"][world["common"].index("--work-dir"):world["common"].index("--bundle")]   # bundles built on use
    return dict(world, cpath=path, candidate=c, w2b_sha=w2b_sha, gate_sha=gate_sha, ccommon=common)


def run(cw, text, name, config, *extra):
    out = cw["tmp"] / name / "s.state.npz"
    rc.main(["translate", text, "--no-render", "--state-out", str(out), "--config", str(config), *extra, *cw["ccommon"]])
    return out, json.loads(out.with_suffix(".json").read_text())


def test_the_candidate_refuses_without_a_stored_non_void_stacked_verdict(cw, capsys):
    text = "cut the onion in half"
    rstore = rc.open_store(f"dir:{cw['tmp'] / 'store'}", cw["tmp"] / "work")
    assert rc.stacked_switch(rstore, cw["candidate"])["reason"] == "no stacked verdict is stored yet"
    with pytest.raises(SystemExit, match="switched on only by the stacked verdict"):     # by path: refused
        run(cw, text, "refused", cw["cpath"])
    assert not (cw["tmp"] / "refused").exists()
    # by its alias: the official configuration, with the message and the fallback in the record
    out, rec = run(cw, text, "fallback", "rc0-candidate")
    err = capsys.readouterr()
    assert "rc0-candidate (rc0-candidate-test) is not switched on: no stacked verdict is stored yet" in err.err
    assert rec["config"]["name"] == cw["config"]["name"] and rec["config"]["status"] == "official"
    assert rec["config"]["requested"] == "rc0-candidate" and rec["config"]["fallback"]["switch"]["on"] is False
    assert rec["config"]["path"] == str(cw["path"]) and "switch" not in rec["config"]
    assert not {"finger_filter", "nmm"} & set(rec) and "meaning_guard" in rec                # the guard stays on
    assert rec["selection"]["entries"] == ["cut", "onion"]                                   # official words only
    _, rec_official = run(cw, text, "official", "rc0-official")
    assert rec["state"]["sha256"] == rec_official["state"]["sha256"]                      # the official output, bit for bit
    # every way the stored verdict can fail to switch it on falls back
    cases = [(dict(void=True), "void"), (dict(void=None), "void"), (dict(kind="other"), "not the declared"),
             (dict(declared_rule_sha256="0" * 64), "not the declared"), (dict(base="v2"), "base"),
             (dict(levers=["V"]), "did not include F+V"), (dict(adopted=None, rc0_form="official"), "did not adopt B+F+V"),
             (dict(adopted="B+F+C+V", rc0_form="B+F+C+V"), "did not adopt B+F+V"),
             (dict(sources=dict(w2b=dict(sha256="0" * 64), gate=dict(sha256=cw["gate_sha"]))), "planned F from another"),
             (dict(sources=None), "planned F from another")]
    for k, (change, reason) in enumerate(cases):
        put(cw["store"], STACKED_KEY, stacked(cw, **change))
        switch = rc.stacked_switch(rc.open_store(f"dir:{cw['tmp'] / 'store'}", cw["tmp"] / f"w{k}"), cw["candidate"])
        assert switch["on"] is False and reason in switch["reason"], (change, switch)
        assert SECRET not in json.dumps(switch)
    out, rec = run(cw, text, "fallback-void", "rc0-candidate")
    assert rec["config"]["fallback"]["switch"]["sha256"] == hashlib.sha256(cw["store"].get(STACKED_KEY)).hexdigest()
    (cw["store"].root / STACKED_KEY).write_text("not json")
    assert "not JSON" in rc.stacked_switch(rc.open_store(f"dir:{cw['tmp'] / 'store'}", cw["tmp"] / "wj"),
                                           cw["candidate"])["reason"]
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err


def test_an_unswitched_candidate_runs_by_path_only_with_allow_candidate(cw):
    out, rec = run(cw, "cut the onion in half", "allowed", cw["cpath"], "--allow-candidate")
    assert rec["config"]["name"] == "rc0-candidate-test" and rec["config"]["switch"]["on"] is False
    assert "not adopted by a declared read" in rec["warnings"][0] and "does not switch it on" in rec["warnings"][0]


def test_a_switched_candidate_runs_official_plus_f_v_guard_and_nmm(cw, capsys):
    text = "cut the onion in half"
    put(cw["store"], STACKED_KEY, stacked(cw))
    _, rec_official = run(cw, text, "official", "rc0-official", "--sample-id", "x")
    out, rec = run(cw, text, "switched", "rc0-candidate", "--sample-id", "x")
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["config"]["name"] == "rc0-candidate-test" and rec["config"]["switch"]["on"] is True
    assert rec["config"]["switch"]["sha256"] == hashlib.sha256(cw["store"].get(STACKED_KEY)).hexdigest()
    assert "switched on by the stacked verdict" in rec["warnings"][0]
    # V: the official words kept in order, the gate's admitted "half" added (generated here: no cache holds it)
    assert rec_official["selection"]["entries"] == ["cut", "onion"] and rec["selection"]["entries"] == ["cut", "onion", "half"]
    half = next(w for w in rec["words"] if w["entry"] == "half")
    assert half["source"] == "generated_here"
    # F: the record names the adopted filter and its verdict; NMM on; the meaning guard on, with V's selector
    assert rec["finger_filter"] == dict(hz=5.0, order=4, adopted="E", verdict=dict(key=W2B_KEY, sha256=cw["w2b_sha"]))
    assert rec["nmm"]["version"] == "nmm-layer-v2" and rec["meaning_guard"]["status"] in ("complete", "uncertain", "incomplete")
    trace = json.loads(Path(rec["meaning_guard"]["trace_file"]["path"]).read_text())
    assert trace["selector"] == "official+contractions+digits+gated" and [e["entry"] for e in trace["plan"]] == rec["selection"]["entries"]
    # the summary line beside the output path
    assert f"{out}\tmeaning: {rec['meaning_guard']['summary']}" in printed.out.splitlines()
    # a contraction whose parts the world's vocabulary lacks stays one unmatched row; with the NMM layer on, the
    # negation is carried by its headshake, and the guard counts it (channel nmm)
    _, rec = run(cw, "I don't cut the onion.", "switched-neg", "rc0-candidate")
    assert rec["selection"]["entries"] == ["cut", "onion"] and "" not in rec["selection"]["unmatched"]
    assert "don't" in rec["selection"]["unmatched"] and rec["meaning_guard"]["nmm_scopes"] is True
    trace = json.loads(Path(rec["meaning_guard"]["trace_file"]["path"]).read_text())
    neg = next(it for it in trace["items"] if it["type"] == "negation")
    assert neg["state"] == "realized" and neg["channels"] == ["nmm"] and "incomplete" not in rec


def test_the_finger_filter_moves_only_the_finger_channels(cw):
    """Same words (no V effect on this sentence), same sample id: the switched state differs from the official one in its
    finger channels and, where the NMM layer draws, in head and face only."""
    from signtranslator.pose.multichannel import MultichannelMotion
    text = "cut the onion"
    put(cw["store"], STACKED_KEY, stacked(cw))
    a, ra = run(cw, text, "o", "rc0-official", "--sample-id", "y")
    b, rb = run(cw, text, "c", "rc0-candidate", "--sample-id", "y")
    assert ra["selection"]["entries"] == rb["selection"]["entries"] == ["cut", "onion"]
    sa, sb = (MultichannelMotion.load(p, expected_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (a, b))
    import numpy as np
    changed = {k for k in sa.channels if not np.array_equal(sa.channels[k].values, sb.channels[k].values)}
    assert {"left_hand", "right_hand"} & changed and changed <= {"left_hand", "right_hand", "head_rotation", "face"}


def test_v_plans_the_free_fixes_and_gated_words_and_the_official_plan_is_unchanged(cw):
    rstore = rc.open_store(f"dir:{cw['tmp'] / 'store'}", cw["tmp"] / "work-v")
    config, sha = rc.load_config(cw["cpath"], allow_candidate=True)
    import round15_stage2_fit as fit
    bundle = rc.build_bundle(rstore, config, sha, fit_store=fit.agc._store(f"dir:{cw['tmp'] / 'store'}"))
    e = bundle["expansion"]
    assert e["extra_vocab"] == {"half": 0.62} and e["fix_targets"] == ["cut", "onion"] and e["gate_sha256"] == cw["gate_sha"]
    assert rc.vocabulary_of(bundle) == dict(bundle["vocabulary"], half=0.62) and "half" not in bundle["vocabulary"]
    assert set(bundle["vocabulary"]) == set(cw["bundle"]["vocabulary"]) and "expansion" not in cw["bundle"]
    for text in ("this is the knife", "cut the onion in half", "I don't cut 2 onions.", "turn the heat off"):
        p = rc.plan_text(bundle, text)
        o = rc.plan_text(cw["bundle"], text)
        assert [w for w in p["entries"] if w in o["entries"]] == o["entries"]            # official words kept, in order
    p = rc.plan_text(bundle, "I don't cut 2 onions.")
    assert any(r.get("via") == "contraction" for r in p["selection"]) and any(r.get("via") == "number" for r in p["selection"])
    # the bundle refuses a gate that is void, has a void marker, allows spelling, or whose admitted list moved
    for k, change in enumerate((dict(void=True), dict(spelling_allowed=True), dict(admitted={"half": 1.0}),
                                dict(admitted={"cut": 1.0}, admitted_sha256=rc.canonical_sha256({"cut": 1.0})))):
        gate = dict(json.loads(cw["store"].get(GATE_KEY)), **change)
        key = f"v{k}/vocab-gate/gate.json"
        sha = put(cw["store"], key, gate)
        g = dict(config["vocabulary_gate"], key=key, sha256=sha, admitted_sha256=gate["admitted_sha256"])
        with pytest.raises(SystemExit):
            rc.gate_expansion(rstore, g, bundle["vocabulary"])
    cw["store"].put("v/vocab-gate/void/marker.json", b"{}")
    with pytest.raises(SystemExit, match="void marker"):
        rc.gate_expansion(rstore, config["vocabulary_gate"], bundle["vocabulary"])


def test_the_bundle_checks_the_finger_verdict(cw):
    rstore = rc.open_store(f"dir:{cw['tmp'] / 'store'}", cw["tmp"] / "work-f")
    f = cw["candidate"]["finger_filter"]
    assert rc.check_finger_verdict(rstore, f)["adopted"] == "E"
    for k, change in enumerate((dict(void=True), dict(adopted="W"), dict(base_arm="v1"), dict(declared_rule_sha256="0" * 64))):
        v = dict(json.loads(cw["store"].get(W2B_KEY)), **change)
        key = f"v{k}/w2b.json"
        sha = put(cw["store"], key, v)
        with pytest.raises(SystemExit, match="does not adopt"):
            rc.check_finger_verdict(rstore, dict(f, verdict=dict(f["verdict"], key=key, sha256=sha)))
    with pytest.raises(SystemExit, match="pinned SHA-256"):
        rc.check_finger_verdict(rstore, dict(f, verdict=dict(f["verdict"], sha256="0" * 64)))


# ---- the meaning summary beside every output ------------------------------------------------------------------------

def test_every_request_prints_its_meaning_summary_beside_the_output(cw, capsys):
    out, rec = run(cw, "I don't cut the onion.", "neg", "rc0-official", "--meaning-guard")
    lines = capsys.readouterr().out.splitlines()
    assert rec["incomplete"] is True and rec["meaning_guard"]["status"] == "incomplete"
    assert lines[-1] == f"{out}\tmeaning: INCOMPLETE: negation 'don't' missing" and lines[-2] == str(out.with_suffix(".json"))
    out, rec = run(cw, "cut the onion", "off", "rc0-official")
    assert capsys.readouterr().out.splitlines()[-1] == f"{out}\tmeaning: not traced (--meaning-guard off)"
    assert "meaning_guard" not in rec
    with pytest.raises(SystemExit, match="nothing to sign"):
        run(cw, "I don't zzzz.", "empty", "rc0-official", "--meaning-guard")
    assert capsys.readouterr().out.splitlines()[-1] == "(no output: nothing to sign)\tmeaning: INCOMPLETE: negation 'don't' missing"


def test_the_record_labels_an_incomplete_video_record_only(cw, monkeypatch):
    """The renderer has no caption card (docs/AVATAR_RENDER.md): the video's record carries the label."""
    import shutil
    fake = dict(renderer="r", resolution=96, frames=1, video_sha256="0" * 64, code="c", acceptance=dict(passed=True, groups={},
                mirror=True), deterministic_rerender=True, verification=dict(max_clock_error_seconds=0.), blender_seconds=1.,
                limitations=[])

    def render(state_path, sha, out_dir, **k):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "avatar.mp4").write_bytes(b"mp4")
        return dict(fake, render_settings_sha256=check["render_settings_sha256"])
    check = {}

    def check_avatar(config, blender):
        check.update(render_settings_sha256="1" * 64)
        return dict(check)
    monkeypatch.setattr(rc, "render", render)
    monkeypatch.setattr(rc, "check_avatar", check_avatar)
    monkeypatch.setattr(rc, "render_summary", lambda v: dict(acceptance=True))
    video = cw["tmp"] / "vid" / "a.mp4"
    rc.main(["translate", "I don't cut the onion.", "--out", str(video), "--config", "rc0-official", "--meaning-guard",
             *cw["ccommon"]])
    rec = json.loads(video.with_suffix(".json").read_text())
    assert rec["incomplete"] is True
    assert rec["video"]["meaning_label"] == dict(status="incomplete", where="record only",
                                                 why="the avatar renderer has no caption or title card")
    shutil.rmtree(cw["tmp"] / "vid")
