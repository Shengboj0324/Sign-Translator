"""Independent review of the RC0 switch to candidate v6 (reports/rc0_v6_switch_review.md): tests that kill the gate mutants which
survived tests/test_rc_translate_candidate_v6.py and tests/test_rc_translate_candidate_v6_review.py (the synthetic world of those
suites; no real verdict is read)."""
import copy
import json

import pytest

import scripts.rc_translate as rc
import tests.test_rc_translate_candidate_v6 as V6

# the synthetic world's fixtures and helpers (not its tests, which run in their own module)
globals().update({k: v for k, v in vars(V6).items() if not k.startswith(("test_", "__"))})
ROOT, SID, TEXT, run, switch, wf_verdict, put = V6.ROOT, V6.SID, V6.TEXT, V6.run, V6.switch, V6.wf_verdict, V6.put
LC_KEY = "l/lexical-miss-confirm/verdict.json"


def test_v6_off_because_v5_is_off_falls_back_through_v5s_own_chain_never_to_v5_unswitched(t6, capsys):  # noqa: F811
    """Without the L-confirm verdict, rc0-candidate-v6 must not run candidate v5 as an unswitched candidate: it falls back to v5, whose
    own switch is off, so v5's chain runs (candidate v4 here), and the record keeps v5's own fallback (``then``)."""
    (t6["tmp"] / "store" / LC_KEY).unlink()
    out, rec = run(t6, TEXT, "v5off", "--config", "rc0-candidate-v6", "--sample-id", SID)
    printed = capsys.readouterr()
    v4name = t6["v4"]["name"]
    fb = rec["config"]["fallback"]
    assert fb["switch"]["on"] is False and fb["switch"]["lmiss"]["on"] is False
    assert fb["then"] is not None and fb["then"]["to"] == v4name and fb["then"]["switch"]["on"] is False
    assert fb["to"] == v4name and fb["path"] == fb["then"]["path"] != str(rc.CANDIDATE_V5)   # N3: the record names the file that ran
    assert rec["config"]["name"] == v4name and "lexical_miss" not in rec and "wrist_freeze" not in rec
    assert "Falling back to RC0 candidate v5" in printed.err and "Falling back to RC0 candidate v4" in printed.err
    _, rec4 = run(t6, TEXT, "v4", "--config", "rc0-candidate-v4", "--sample-id", SID)
    assert rec4["state"]["sha256"] == rec["state"]["sha256"]


def test_the_switch_itself_refuses_a_config_that_is_not_the_pinned_v6(t6):  # noqa: F811
    """``wfreeze_switch`` called on a v6 whose canonical hash is not ``CANDIDATE_V6_CONFIG_SHA256`` (here only its description) is off,
    whatever the store holds (the alias check in ``load_switched`` is not the only guard)."""
    c = copy.deepcopy(t6["v6"])
    c["description"] = c["description"] + " (edited)"
    s = rc.wfreeze_switch(rc.open_store(spec(t6), t6["tmp"] / "cfg"), c, spec(t6))
    assert s["on"] is False and "not the pinned candidate v6" in s["reason"] and s["lmiss"] is None


def test_the_switch_itself_refuses_a_config_naming_another_verdict(t6, monkeypatch):  # noqa: F811
    c = copy.deepcopy(t6["v6"])
    c["wrist_freeze"]["verdict"]["key"] = "w/other/verdict.json"
    monkeypatch.setattr(rc, "CANDIDATE_V6_CONFIG_SHA256", rc.canonical_sha256(c))
    s = rc.wfreeze_switch(rc.open_store(spec(t6), t6["tmp"] / "key"), c, spec(t6))
    assert s["on"] is False and "does not name the stage-B verdict pinned in code" in s["reason"]


def test_the_switch_refuses_another_store_before_reading_v5s_verdicts(t6):  # noqa: F811
    s = rc.wfreeze_switch(rc.open_store(spec(t6), t6["tmp"] / "ws"), t6["v6"], "dir:/elsewhere")
    assert s["on"] is False and s["reason"].startswith("the switch reads the verdicts only from") and s["lmiss"] is None


def test_a_cached_copy_of_the_stage_b_verdict_is_never_read(t6):  # noqa: F811
    """As for candidate v5: a good stage-B verdict left in the local object cache does not switch v6 on once the stored object
    changed (other bytes), and a void stored verdict is read as void even with a good cached copy."""
    store = rc.open_store(spec(t6), t6["tmp"] / "wcache")
    assert rc.wfreeze_switch(store, t6["v6"], spec(t6))["on"] is True
    store.get(V6.WF_KEY)
    assert store._path(V6.WF_KEY).exists()
    good = store._path(V6.WF_KEY).read_bytes()
    put(t6["store"], V6.WF_KEY, wf_verdict(note="changed in the store"))
    s = rc.wfreeze_switch(store, t6["v6"], spec(t6))
    assert s["on"] is False and "not the one pinned in code (WF_VERDICT_SHA256)" in s["reason"]
    c = t6["install"](wf_verdict(void=True))                  # the pin follows the void verdict: it is read, and refused as void
    store._path(V6.WF_KEY).write_bytes(good)
    s = rc.wfreeze_switch(store, c, spec(t6))
    assert s["on"] is False and "void" in s["reason"]


def test_the_compose_check_refuses_a_freeze_whose_plan_is_not_r_p_ls(t6, monkeypatch):  # noqa: F811
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "wrist_comp"))
    import engine as ENG
    real = ENG.compose_variant

    def replanned(b, res, states, words, groups, frames, variant, **kw):
        st, rec = real(b, res, states, words, groups, frames, variant, **kw)
        if variant:
            rec = dict(rec, cores=[int(x) + 1 for x in rec["cores"]])
        return st, rec
    monkeypatch.setattr(ENG, "compose_variant", replanned)
    with pytest.raises(SystemExit, match="FL0.1's plan is not R\\+P\\+L's"):
        run(t6, TEXT, "replanned", "--config", "rc0-candidate-v6", "--sample-id", SID)
