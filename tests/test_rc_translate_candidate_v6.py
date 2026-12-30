"""RC0 candidate v6 (``configs/rc0/candidate_v6.json``): candidate v5 with FL0.1, the left-margin freeze, in the composition (the wrist
freeze read's engine, ``scripts/wrist_comp/engine.compose_variant``). Since the stage-B verdict was pinned (2026-12-30) ``rc0`` names candidate v6. ``wfreeze_switch``
switches it on only when the stage-B verdict (pinned by ``WF_VERDICT_SHA256`` under the declared rule ``WF_RULE_SHA256``) adopts FL0.1
and candidate v5's four verdicts stand; otherwise ``rc0-candidate-v6`` falls back to candidate v5 first, visibly. Uses the synthetic
world of tests/test_rc0_candidate_v5.py (its candidate v5 and fixture verdicts in a DirectoryStore; no real verdict is read)."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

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

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_V6 = ROOT / "configs" / "rc0" / "candidate_v6.json"
WF_KEY = "w/wrist-freeze-read/stage-b/verdict.json"
RULE = "R" * 64


def committed():
    return json.loads(CANDIDATE_V6.read_text())


def wf_verdict(**change):
    """A fixture stage-B verdict that switches the world's v6 on (adopted), with ``change`` applied (None deletes)."""
    v = dict(kind=rc.WF_VERDICT_KIND, stage="B", declared_rule_sha256=RULE, void=False, adopted=True, decision=list(rc.WF_DECISION),
             outcome="FL0.1 passes: adopted (non-inferior)", figures=dict(margin=SECRET))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


@pytest.fixture
def t6(t5, monkeypatch):  # noqa: F811
    """t5's world (candidate v5 switched on) with t5's v5 as the pinned candidate v5, candidate v6 built from it plus the committed v6's
    FL0.1 component, the stage-B verdict and the rule pinned (as they will be once both exist), and the alias rc0-candidate-v6 pointing at
    v6. ``install(payload, pin=True)`` stores a stage-B verdict and re-pins everything that names its hash."""
    t = dict(t5)
    monkeypatch.setattr(rc, "CANDIDATE_V5", t5["v5path"])
    monkeypatch.setattr(rc, "CANDIDATE_V5_NAME", t5["v5"]["name"])
    monkeypatch.setattr(rc, "WF_VERDICT_KEY", WF_KEY)
    v6 = copy.deepcopy(t5["v5"])
    v6.update(name="rc0-candidate-v6-test", wrist_freeze=copy.deepcopy(committed()["wrist_freeze"]))
    v6["wrist_freeze"].update(base_candidate=dict(name=t5["v5"]["name"], sha256=rc.CANDIDATE_V5_CONFIG_SHA256))
    v6["wrist_freeze"]["verdict"].update(key=WF_KEY)
    path = t5["tmp"] / "candidate_v6.json"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v6": path}))

    def install(payload, config=None, pin=True):
        sha = put(t5["store"], WF_KEY, payload)
        c = copy.deepcopy(config or v6)
        monkeypatch.setattr(rc, "WF_VERDICT_SHA256", sha if pin else None)
        monkeypatch.setattr(rc, "WF_RULE_SHA256", RULE if pin else None)
        monkeypatch.setattr(rc, "CANDIDATE_V6_CONFIG_SHA256", rc.canonical_sha256(c))
        write(t5["tmp"], c, "candidate_v6.json")
        t["v6"] = c
        return c
    t.update(v6path=path, install=install)
    install(wf_verdict())
    return t


def switch(t, k="w"):
    return rc.wfreeze_switch(rc.open_store(spec(t), t["tmp"] / k), t["v6"], spec(t))


# ---- the committed configuration -----------------------------------------------------------------------------------------------

def test_the_committed_v6_is_v5_plus_the_freeze_and_rc0_names_v6():
    c, _ = rc.load_config(CANDIDATE_V6, allow_candidate=True)
    v5 = json.loads((ROOT / "configs/rc0/candidate_v5.json").read_text())
    assert rc.is_wfreeze(c) and not rc.is_wfreeze(v5) and rc.canonical_sha256(c) == rc.CANDIDATE_V6_CONFIG_SHA256
    assert {k for k in set(c) | set(v5) if c.get(k) != v5.get(k)} == {"name", "description", "sources", "wrist_freeze"}
    assert c["wrist_freeze"]["variant"] == rc.WF_VARIANT == {"freeze": {"left": 0.1}}
    assert c["wrist_freeze"]["base_candidate"] == dict(name="rc0-candidate-v5", sha256=rc.CANDIDATE_V5_CONFIG_SHA256)
    assert rc.CONFIG_ALIASES["rc0"] == rc.CANDIDATE_V6 == rc.CONFIG_ALIASES["rc0-candidate-v6"] and rc.RC0_TARGET == rc.CANDIDATE_V6
    assert rc.WF_RULE_SHA256 == "8eb6f61f1a295e7aa9492e1578047fd2b56787428c73c51ef7b73a10a94ab43c"           # redeclared 2026-12-30 00:40 UTC
    assert rc.WF_VERDICT_SHA256 == "788e74034ef8d37578b848442bfede0953bb4f51641a3251735adc25a32814a2"        # stage B, adopted
    assert rc.wfreeze_code_misses() == []                                                 # the pins are this tree's bytes
    with pytest.raises(SystemExit, match="candidate configuration"):
        rc.load_config(CANDIDATE_V6)


def test_v5_is_unchanged_by_v6():
    assert rc.canonical_sha256(json.loads((ROOT / "configs/rc0/candidate_v5.json").read_text())) == rc.CANDIDATE_V5_CONFIG_SHA256
    assert rc.lmiss_code_misses() == [] and rc.avatar_code_digest().startswith("5ea19db3")


# ---- the switch and the fallback -------------------------------------------------------------------------------------------------

def test_switched_on_v6_runs_the_freeze_on_v5s_words_and_frames(t6, capsys):
    out, rec = run(t6, TEXT, "v6", "--config", "rc0-candidate-v6", "--sample-id", SID)
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["form"] == "rc0-candidate-v6-test" and "fallback" not in rec["config"]
    s = rec["config"]["switch"]
    assert s["on"] is True and s["lmiss"]["on"] is True and s["sha256"] == rc.WF_VERDICT_SHA256
    wf = rec["wrist_freeze"]
    assert wf["variant"] == rc.WF_VARIANT and wf["checked_against"].startswith("engine.compose_variant")
    assert rec["lexical_miss"]["frames"] == rec["state"]["frames"]
    _, rec5 = run(t6, TEXT, "v5", "--config", "rc0-candidate-v5", "--sample-id", SID)
    assert (rec5["state"]["sha256"] != rec["state"]["sha256"]) == (wf["frozen_frames"] > 0)
    assert rec5["form"] == t6["v5"]["name"] and "wrist_freeze" not in rec5


def test_without_the_pins_v6_falls_back_to_v5_visibly(t6, capsys):
    t6["install"](wf_verdict(), pin=False)
    out, rec = run(t6, TEXT, "fb", "--config", "rc0-candidate-v6", "--sample-id", SID)
    printed = capsys.readouterr()
    v5name = t6["v5"]["name"]
    assert rec["form"].startswith(f"{v5name} (FALLBACK: the wrist freeze read's stage-B verdict is not pinned in code yet")
    assert "Falling back to RC0 candidate v5" in printed.err and "FL0.1, the left-margin freeze, is off" in printed.err
    fb = rec["config"]["fallback"]
    assert fb["to"] == v5name and fb["switch"]["on"] is False and fb["switch"]["lmiss"]["on"] is True and fb["then"] is None
    assert "wrist_freeze" not in rec and rec["config"]["switch"]["on"] is True
    _, rec5 = run(t6, TEXT, "v5", "--config", "rc0-candidate-v5", "--sample-id", SID)
    assert rec5["state"]["sha256"] == rec["state"]["sha256"]
    with pytest.raises(SystemExit, match="switched on only by the wrist freeze read's stage-B verdict"):
        run(t6, TEXT, "by-path", "--config", str(t6["v6path"]))
    with pytest.raises(SystemExit, match="--require-switch"):
        run(t6, TEXT, "req", "--config", "rc0-candidate-v6", "--require-switch")


def test_every_way_the_verdict_can_fail_switches_it_off(t6, monkeypatch):
    cases = [(dict(void=True), "void"), (dict(void=None), "void"), (dict(adopted=False), "did not adopt"), (dict(adopted=None), "did not adopt"),
             (dict(decision=["R+P+L", "R+P"]), "decision"), (dict(decision=None), "decision"),
             (dict(outcome="not adopted: ['primary_non_inferior']"), "outcome"), (dict(outcome=None), "outcome"),
             (dict(kind="wrist-freeze-read-stage-a-verdict"), "not the declared"), (dict(stage="A"), "not the declared"),
             (dict(declared_rule_sha256="0" * 64), "not the declared")]
    for k, (change, reason) in enumerate(cases):
        t6["install"](wf_verdict(**change))
        s = switch(t6, f"w{k}")
        assert s["on"] is False and reason in s["reason"] and s["lmiss"]["on"] is True, (change, s)
        assert SECRET not in json.dumps(s)
    t6["install"](wf_verdict())
    assert switch(t6, "ok")["on"] is True
    monkeypatch.setattr(rc, "WF_VERDICT_SHA256", "0" * 64)
    assert "not the one pinned in code" in switch(t6, "pin")["reason"]
    t6["install"](wf_verdict())
    put(t6["store"], "w/wrist-freeze-read/stage-b/void/x.json", dict(void=True))
    assert "void marker" in switch(t6, "void")["reason"]
    (t6["tmp"] / "store" / "w/wrist-freeze-read/stage-b/void/x.json").unlink()
    (t6["tmp"] / "store" / WF_KEY).unlink()
    assert "no stage-B verdict is stored" in switch(t6, "none")["reason"]
    assert "only from" in rc.wfreeze_switch(rc.open_store(spec(t6), t6["tmp"] / "ws"), t6["v6"], "dir:/elsewhere")["reason"]


def test_v6_is_off_when_v5_is_off(t6):
    (t6["tmp"] / "store" / "l/lexical-miss-confirm/verdict.json").unlink()
    s = switch(t6, "v5off")
    assert s["on"] is False and "candidate v5's switch is off" in s["reason"] and s["lmiss"]["on"] is False


def test_an_edited_freeze_switches_v6_off(t6, tmp_path, monkeypatch):
    root = tmp_path / "code"
    for f in rc.wfreeze_code_pins():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, root / f)
    monkeypatch.setattr(rc, "WF_CODE_ROOT", root)
    assert switch(t6, "same")["on"] is True
    p = root / "signtranslator/generation/wrist_composition.py"
    p.write_text(p.read_text().replace("FINAL_LENGTHENING = round(0.583 / 0.349, 3)", "FINAL_LENGTHENING = 1.5"))
    s = switch(t6, "edited")
    assert s["on"] is False and "signtranslator/generation/wrist_composition.py" in s["reason"]


def test_the_pins_file_is_itself_pinned(t6, tmp_path, monkeypatch):
    edited = tmp_path / "pins.json"
    body = json.loads(rc.WF_CODE_PINS.read_text())
    body["files"].pop("scripts/round20_lib.py")
    edited.write_text(json.dumps(body))
    monkeypatch.setattr(rc, "WF_CODE_PINS", edited)
    assert any("WF_CODE_PINS_SHA256" in m for m in rc.wfreeze_code_misses())


# ---- the configuration's checks ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, message", [
    (lambda m: m.update(variant={"freeze": {"left": 0.2}}), "wrist_freeze.variant"),
    (lambda m: m.update(variant={"trim": 0.2}), "wrist_freeze.variant"),
    (lambda m: m.pop("engine"), "wrist_freeze: exactly"),
    (lambda m: m.update(module="x"), "wrist_freeze: rule"),
    (lambda m: m["verdict"].update(decision=["a", "b"]), "wrist_freeze.verdict.decision"),
    (lambda m: m["verdict"].update(kind="other"), "stage-B verdict pinned in code"),
    (lambda m: m["base_candidate"].update(sha256="0" * 64), "not candidate v5 as pinned")])
def test_v6_component_errors(change, message, tmp_path):
    c = committed()
    change(c["wrist_freeze"])
    with pytest.raises(SystemExit, match=message):
        rc.load_config(write(tmp_path, c, "v6.json"), allow_candidate=True)


def test_v6_must_be_v5_plus_the_freeze_only(tmp_path):
    c = committed()
    c["composition"] = dict(c["composition"], core_margin=0.)
    with pytest.raises(SystemExit, match="candidate v6 must be candidate v5 plus FL0.1 only"):
        rc.load_config(write(tmp_path, c, "v6.json"), allow_candidate=True)
    c = committed()
    del c["lexical_miss"]
    with pytest.raises(SystemExit):
        rc.load_config(write(tmp_path, c, "v6b.json"), allow_candidate=True)


def test_the_alias_refuses_an_edited_v6(tmp_path, monkeypatch):
    c = committed()
    c["description"] = c["description"] + " (edited)"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v6": write(tmp_path, c, "edited.json")}))
    with pytest.raises(SystemExit, match="edited candidate file is refused"):
        rc.load_switched("rc0-candidate-v6", allow_candidate=False, store_factory=lambda: None)


def test_switch_chain_lists_v6_then_v5_then_v4():
    s = dict(on=False, lmiss=dict(on=True, mpack=dict(on=True, tstar=dict(on=True, timed=dict(on=True)))))
    assert len(rc.switch_chain(s)) == 5


def test_the_compose_check_refuses_a_base_that_is_not_v5s(t6, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "wrist_comp"))
    import engine as ENG
    real = ENG.compose_variant

    def shifted(b, res, states, words, groups, frames, variant, **kw):
        st, rec = real(b, res, states, words, groups, frames, variant, **kw)
        if variant is None:
            from dataclasses import replace
            c = st.channels["body"]
            st = replace(st, channels=dict(st.channels, body=replace(c, values=c.values * 1.001)))
        return st, rec
    monkeypatch.setattr(ENG, "compose_variant", shifted)
    with pytest.raises(SystemExit, match="not R\\+P\\+L's checked composition"):
        run(t6, TEXT, "shifted", "--config", "rc0-candidate-v6", "--sample-id", SID)


def test_the_pins_file_carries_kind_and_files_only(tmp_path, monkeypatch):
    """Review N6: no unchecked commit placeholder; a pins file with any other field is refused even at its own pinned hash."""
    body = json.loads(rc.WF_CODE_PINS.read_text())
    assert set(body) == {"kind", "files"} and body["kind"] == "rc0-candidate-v6-code-pins"
    edited = tmp_path / "pins.json"
    edited.write_text(json.dumps(dict(body, commit="pending")))
    monkeypatch.setattr(rc, "WF_CODE_PINS", edited)
    monkeypatch.setattr(rc, "WF_CODE_PINS_SHA256", hashlib.sha256(edited.read_bytes()).hexdigest())
    assert any("kind and files only" in m for m in rc.wfreeze_code_misses())


def test_the_committed_switch_read_found_v6_on_with_the_pinned_verdict():
    """``rc0_candidate_v6_check.py switch`` read the switch from R2 as translate does (this suite runs without R2 credentials): on, under
    the pinned verdict, rule, config and code, every verdict of the chain on."""
    r = json.loads((ROOT / "reports" / "rc0_candidate_v6_switch.json").read_text())
    assert r["on"] is True and r["rc0"] == "configs/rc0/candidate_v6.json" and r["code_misses"] == []
    assert r["wf_verdict_sha256_pinned"] == rc.WF_VERDICT_SHA256 and r["wf_rule_sha256_pinned"] == rc.WF_RULE_SHA256
    assert r["config_sha256"] == rc.CANDIDATE_V6_CONFIG_SHA256 and r["code_pins_sha256"] == rc.WF_CODE_PINS_SHA256
    assert [(x["key"], x["sha256"], x["on"]) for x in r["chain"]] == [
        (rc.WF_VERDICT_KEY, rc.WF_VERDICT_SHA256, True), (rc.LC_VERDICT_KEY, rc.LC_VERDICT_SHA256, True),
        (rc.MP_VERDICT_KEY, rc.MP_VERDICT_SHA256, True), (rc.TSTAR_VERDICT_KEY, rc.TSTAR_VERDICT_SHA256, True),
        (rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_SHA256, True)]


def test_every_v6_pinned_hash_is_the_files_hash_at_the_redeclaring_commit():
    """The freeze's code as pinned is the code the stage-B read ran (the bundle frozen at 876d6f2)."""
    import subprocess
    pins = rc.wfreeze_code_pins()
    for rel, sha in pins.items():
        out = subprocess.run(["git", "-C", str(ROOT), "show", f"876d6f2:{rel}"], capture_output=True)
        if out.returncode != 0:
            pytest.skip("no git history (content-only archive)")
        assert hashlib.sha256(out.stdout).hexdigest() == sha, rel


def test_the_v6_ledger_row():
    """reports/wrist_drift_ledger_v6.json: v5's ledger plus FL0.1's row from the pinned stage-B verdict: its change on dm70-fresh-v1-test,
    the latest level FL0.1's there, every reading inside the span, the release bar met."""
    led = json.loads((ROOT / "reports" / "wrist_drift_ledger_v6.json").read_text())
    v5 = json.loads((ROOT / "reports" / "wrist_drift_ledger_v5.json").read_text())
    assert led["rows"][:-1] == v5["rows"]
    row = led["rows"][-1]
    assert row["verdict"] == rc.WF_VERDICT_SHA256 and row["set"] == "dm70-fresh-v1-test" and row["guard_passed"] and row["aim_passed"]
    assert row["change"] == {"pooled": -0.066073, "left": -0.132147, "right": 0.0}
    assert led["latest_level"] == {"pooled": 1.42035, "left": 1.40024, "right": 1.44046}
    assert led["outside_span"] == {"pooled": 0.0, "left": 0.0, "right": 0.0} and led["release_bar"]["met"] is True
    for s in ("pooled", "left", "right"):
        assert led["cumulative"][s] == pytest.approx(v5["cumulative"][s] + row["change"][s], abs=1e-6)
    # the release bar reads raw and 3 Hz; v5 was already inside on this set, and on v5's own (OpenASL) levels pooled stays outside
    assert led["latest_level_3hz"] == {"pooled": 1.11742, "left": 1.12843, "right": 1.1064} and not any(led["outside_span_3hz"].values())
    assert led["release_bar"]["readings"] == "raw and 3 Hz, pooled, left and right" and "seen host" in led["release_bar"]["set"].lower()
    assert "not FL0.1 alone" in led["release_bar"]["caution"]
    assert led["v5_on_same_set"]["level"] == {"pooled": 1.48642, "left": 1.53238, "right": 1.44046}
    assert not any(led["v5_on_same_set"]["outside_span"].values())
    proj = led["projected_on_v5_set"]
    assert proj["v5_level"] == v5["latest_level"] and proj["level"]["pooled"] == pytest.approx(1.55694, abs=1e-6)
    assert proj["outside_span"]["pooled"] == pytest.approx(0.01126, abs=1e-6) and proj["outside_span"]["left"] == 0


def test_every_release_bar_claim_in_the_docs_says_v5_was_already_inside():
    """Review B1: wherever a doc says FL0.1's readings are inside the span on DailyMoth news, it also says RC0 v5 already was, and the
    OpenASL projection (pooled about 1.557 above 1.546) is stated; the freeze never "brings" RC0 inside; FLEURS decided nothing."""
    for rel in ("docs/MODEL_CARD.md", "docs/RC0_README_DRAFT.md", "docs/RC0_DEMO.md"):
        text = (ROOT / rel).read_text()
        assert "brings its raw wrist readings inside" not in text and "condition is met" not in text and "+ 450 FLEURS" not in text
        assert "already" in text and "1.557" in text and "1.546" in text, rel
