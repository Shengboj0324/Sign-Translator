"""RC0 candidate v7b (``configs/rc0/candidate_v7b.json``): candidate v6 with N1, the negation headshake alone, drawn after composition
(``signtranslator/grammar/negation_nmm.py``). ``negnmm_switch`` switches it on only when the grammar read's verdict (pinned by
``GR_VERDICT_SHA256`` under the declared rule ``GR_RULE_SHA256``) adopts N1 and candidate v6's five verdicts stand; otherwise
``rc0-candidate-v7b`` falls back to candidate v6 first, visibly. ``rc0`` stays candidate v6. Uses the synthetic world of
tests/test_rc_translate_candidate_v6.py (no real verdict is read)."""
import copy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

import scripts.rc_translate as rc
from tests.test_rc_translate import official, write, world  # noqa: F401  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401
from tests.test_rc_translate_candidate import SECRET, cw, put  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v2 import TEXT, load, tw  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v3 import t3  # noqa: F401  (fixture)
from tests.test_rc0_candidate_v4 import SID, spec, t4  # noqa: F401  (fixture)
from tests.test_rc0_candidate_v5 import run, t5  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v6 import t6  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_V7B = ROOT / "configs" / "rc0" / "candidate_v7b.json"
GR_KEY = "g/grammar-read/verdict.json"
RULE = "G" * 64
NEG_TEXT = "do not cut the onion in half"


def committed():
    return json.loads(CANDIDATE_V7B.read_text())


def gr_verdict(**change):
    v = dict(kind=rc.GR_VERDICT_KIND, phase="decide", rule_sha256=RULE, n1=dict(adopted=True, primary=dict(secret=SECRET)),
             wf3=dict(adopted=False))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


@pytest.fixture
def t7(t6, monkeypatch):  # noqa: F811
    """t6's world (candidate v6 switched on) with t6's v6 as the pinned candidate v6, candidate v7b built from it plus the committed
    v7b's N1 component, the grammar verdict and its rule pinned, and the alias rc0-candidate-v7b pointing at v7b."""
    t = dict(t6)
    monkeypatch.setattr(rc, "CANDIDATE_V6", t6["v6path"])
    monkeypatch.setattr(rc, "CANDIDATE_V6_NAME", t6["v6"]["name"])
    monkeypatch.setattr(rc, "GR_VERDICT_KEY", GR_KEY)
    v7 = copy.deepcopy(t6["v6"])
    v7.update(name="rc0-candidate-v7b-test", negation_nmm=copy.deepcopy(committed()["negation_nmm"]))
    v7["negation_nmm"].update(base_candidate=dict(name=t6["v6"]["name"], sha256=rc.CANDIDATE_V6_CONFIG_SHA256))
    v7["negation_nmm"]["verdict"].update(key=GR_KEY)
    path = t6["tmp"] / "candidate_v7b.json"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v7b": path}))

    def install(payload, config=None, pin=True):
        sha = put(t6["store"], GR_KEY, payload)
        c = copy.deepcopy(config or v7)
        monkeypatch.setattr(rc, "GR_VERDICT_SHA256", sha if pin else None)
        monkeypatch.setattr(rc, "GR_RULE_SHA256", RULE if pin else None)
        monkeypatch.setattr(rc, "CANDIDATE_V7B_CONFIG_SHA256", rc.canonical_sha256(c))
        write(t6["tmp"], c, "candidate_v7b.json")
        t["v7"] = c
        return c
    t.update(v7path=path, install=install)
    install(gr_verdict())
    return t


def switch(t, k="g"):
    return rc.negnmm_switch(rc.open_store(spec(t), t["tmp"] / k), t["v7"], spec(t))


# ---- the committed configuration -----------------------------------------------------------------------------------------------

def test_the_committed_v7b_is_v6_plus_n1_and_rc0_stays_v6():
    c, _ = rc.load_config(CANDIDATE_V7B, allow_candidate=True)
    v6 = json.loads((ROOT / "configs/rc0/candidate_v6.json").read_text())
    assert rc.is_negnmm(c) and not rc.is_negnmm(v6) and rc.canonical_sha256(c) == rc.CANDIDATE_V7B_CONFIG_SHA256
    assert {k for k in set(c) | set(v6) if c.get(k) != v6.get(k)} == {"name", "description", "sources", "negation_nmm"}
    m = c["negation_nmm"]
    assert m["base_candidate"] == dict(name="rc0-candidate-v6", sha256=rc.CANDIDATE_V6_CONFIG_SHA256)
    assert (m["layer"], m["parameters_sha256"]) == (rc.nmm_settings()["version"], rc.nmm_settings()["parameters_sha256"])
    assert m["verdict"] == dict(key=rc.GR_VERDICT_KEY, kind=rc.GR_VERDICT_KIND, lever="n1")
    assert rc.CONFIG_ALIASES["rc0"] == rc.CANDIDATE_V6 and rc.CONFIG_ALIASES["rc0-candidate-v7b"] == rc.CANDIDATE_V7B
    assert rc.negnmm_code_misses() == []
    with pytest.raises(SystemExit, match="candidate configuration"):
        rc.load_config(CANDIDATE_V7B)


def test_v6_and_its_pins_are_unchanged_by_v7b():
    assert rc.canonical_sha256(json.loads((ROOT / "configs/rc0/candidate_v6.json").read_text())) == rc.CANDIDATE_V6_CONFIG_SHA256
    assert rc.wfreeze_code_misses() == [] and rc.lmiss_code_misses() == [] and rc.avatar_code_digest().startswith("5ea19db3")


# ---- the switch and the fallback -------------------------------------------------------------------------------------------------

def test_switched_on_v7b_draws_the_headshake_on_v6s_composition_only(t7, capsys):
    out, rec = run(t7, NEG_TEXT, "v7b", "--config", "rc0-candidate-v7b", "--sample-id", SID)
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["form"] == "rc0-candidate-v7b-test" and "fallback" not in rec["config"]
    s = rec["config"]["switch"]
    assert s["on"] is True and s["wfreeze"]["on"] is True and s["sha256"] == rc.GR_VERDICT_SHA256
    n1 = rec["negation_nmm"]
    assert n1["version"] == rc.NEGNMM_VERSION and n1["markers"] and {m["marker"] for m in n1["markers"]} == {"negation"}
    out6, rec6 = run(t7, NEG_TEXT, "v6", "--config", "rc0-candidate-v6", "--sample-id", SID)
    assert "negation_nmm" not in rec6 and rec6["form"] == t7["v6"]["name"]
    a, b = load(out6, rec6), load(out, rec)
    assert a.timestamps.tolist() == b.timestamps.tolist() and set(a.channels) == set(b.channels)
    for name in a.channels:
        same = np.array_equal(a.channels[name].values, b.channels[name].values)
        if name == "head_rotation":
            assert not same                                  # the headshake
        elif name != "face":                                 # the brows move only where the state holds brow coefficients
            assert same, name
    assert ("face_baseline_file" in rec) == (not np.array_equal(a.channels["face"].values, b.channels["face"].values))


def test_an_unnegated_text_is_v6_bit_for_bit(t7):
    _, rec = run(t7, TEXT, "plain", "--config", "rc0-candidate-v7b", "--sample-id", SID)
    _, rec6 = run(t7, TEXT, "plain6", "--config", "rc0-candidate-v6", "--sample-id", SID)
    assert rec["negation_nmm"]["markers"] == [] and rec["state"]["sha256"] == rec6["state"]["sha256"]


def test_without_the_pins_v7b_falls_back_to_v6_visibly(t7, capsys):
    t7["install"](gr_verdict(), pin=False)
    out, rec = run(t7, NEG_TEXT, "fb", "--config", "rc0-candidate-v7b", "--sample-id", SID)
    printed = capsys.readouterr()
    assert rec["form"].startswith(f"{t7['v6']['name']} (FALLBACK: the grammar read's verdict is not pinned in code yet")
    assert "Falling back to RC0 candidate v6" in printed.err and "N1, the negation headshake, is off" in printed.err
    fb = rec["config"]["fallback"]
    assert fb["to"] == t7["v6"]["name"] and fb["switch"]["on"] is False and fb["switch"]["wfreeze"]["on"] is True
    assert "negation_nmm" not in rec
    with pytest.raises(SystemExit, match="switched on only by the grammar read's verdict"):
        run(t7, NEG_TEXT, "by-path", "--config", str(t7["v7path"]))
    with pytest.raises(SystemExit, match="--require-switch"):
        run(t7, NEG_TEXT, "req", "--config", "rc0-candidate-v7b", "--require-switch")


def test_every_way_the_verdict_can_fail_switches_it_off(t7, monkeypatch):
    cases = [(dict(n1=dict(adopted=False)), "did not adopt"), (dict(n1=None), "did not adopt"), (dict(n1=dict()), "did not adopt"),
             (dict(kind="other"), "not the declared"), (dict(phase="n1"), "not the declared"),
             (dict(rule_sha256="0" * 64), "not the declared")]
    for k, (change, reason) in enumerate(cases):
        t7["install"](gr_verdict(**change))
        s = switch(t7, f"g{k}")
        assert s["on"] is False and reason in s["reason"] and s["wfreeze"]["on"] is True, (change, s)
        assert SECRET not in json.dumps(s)
    t7["install"](gr_verdict())
    assert switch(t7, "ok")["on"] is True
    monkeypatch.setattr(rc, "GR_VERDICT_SHA256", "0" * 64)
    assert "not the one pinned in code" in switch(t7, "pin")["reason"]
    t7["install"](gr_verdict())
    (t7["tmp"] / "store" / GR_KEY).unlink()
    assert "no grammar read verdict is stored" in switch(t7, "none")["reason"]
    assert "only from" in rc.negnmm_switch(rc.open_store(spec(t7), t7["tmp"] / "gs"), t7["v7"], "dir:/elsewhere")["reason"]


def test_v7b_is_off_when_v6_is_off(t7):
    (t7["tmp"] / "store" / "w/wrist-freeze-read/stage-b/verdict.json").unlink()
    s = switch(t7, "v6off")
    assert s["on"] is False and "candidate v6's switch is off" in s["reason"] and s["wfreeze"]["on"] is False


def test_an_edited_n1_switches_v7b_off(t7, tmp_path, monkeypatch):
    root = tmp_path / "code"
    for f in rc.negnmm_code_pins():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, root / f)
    monkeypatch.setattr(rc, "GR_CODE_ROOT", root)
    assert switch(t7, "same")["on"] is True
    p = root / "signtranslator/grammar/negation_nmm.py"
    p.write_text(p.read_text().replace('MARKER = "negation"', 'MARKER = "wh"'))
    s = switch(t7, "edited")
    assert s["on"] is False and "signtranslator/grammar/negation_nmm.py" in s["reason"]


def test_nmm_is_refused_with_v7b(t7):
    with pytest.raises(SystemExit, match="would draw it twice"):
        run(t7, NEG_TEXT, "nmm", "--config", "rc0-candidate-v7b", "--nmm")


# ---- the configuration's checks ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    (lambda m: m.pop("layer"), "negation_nmm: exactly"),
    (lambda m: m.update(module="x"), "negation_nmm: rule"),
    (lambda m: m.update(version="x"), "negation_nmm: rule"),
    (lambda m: m.update(parameters_sha256="0" * 64), "the NMM layer here"),
    (lambda m: m["verdict"].update(lever="wf3"), "negation_nmm.verdict.lever"),
    (lambda m: m["verdict"].update(kind="other"), "grammar read's verdict pinned in code"),
    (lambda m: m["base_candidate"].update(sha256="0" * 64), "not candidate v6 as pinned")])
def test_v7b_component_errors(change, message, tmp_path):
    c = committed()
    change(c["negation_nmm"])
    with pytest.raises(SystemExit, match=message):
        rc.load_config(write(tmp_path, c, "v7b.json"), allow_candidate=True)


def test_v7b_must_be_v6_plus_n1_only(tmp_path):
    c = committed()
    c["composition"] = dict(c["composition"], core_margin=0.)
    with pytest.raises(SystemExit, match="candidate v7b must be candidate v6 plus N1 only"):
        rc.load_config(write(tmp_path, c, "v7b.json"), allow_candidate=True)
    c = committed()
    del c["wrist_freeze"]
    with pytest.raises(SystemExit, match="needs wrist_freeze"):
        rc.load_config(write(tmp_path, c, "v7b2.json"), allow_candidate=True)
    c = committed()
    c["nmm"] = dict(on=True, version="nmm-layer-v2", parameters_sha256="0" * 64, module="m", report="r")
    with pytest.raises(SystemExit, match="one at most"):
        rc.load_config(write(tmp_path, c, "v7b3.json"), allow_candidate=True)


def test_the_alias_refuses_an_edited_v7b(tmp_path, monkeypatch):
    c = committed()
    c["description"] = c["description"] + " (edited)"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v7b": write(tmp_path, c, "edited.json")}))
    with pytest.raises(SystemExit, match="edited candidate file is refused"):
        rc.load_switched("rc0-candidate-v7b", allow_candidate=False, store_factory=lambda: None)


def test_switch_chain_lists_v7b_then_v6_down_to_v2():
    s = dict(on=False, wfreeze=dict(on=True, lmiss=dict(on=True, mpack=dict(on=True, tstar=dict(on=True, timed=dict(on=True))))))
    assert len(rc.switch_chain(s)) == 6


def test_the_pins_file_is_itself_pinned(tmp_path, monkeypatch):
    body = json.loads(rc.GR_CODE_PINS.read_text())
    assert set(body) == {"kind", "files"} and body["kind"] == "rc0-candidate-v7b-code-pins"
    edited = tmp_path / "pins.json"
    body["files"].pop("signtranslator/grammar/nmm_layer.py")
    edited.write_text(json.dumps(body))
    monkeypatch.setattr(rc, "GR_CODE_PINS", edited)
    assert any("GR_CODE_PINS_SHA256" in m for m in rc.negnmm_code_misses())
