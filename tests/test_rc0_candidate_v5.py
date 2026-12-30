"""RC0 candidate v5 (``configs/rc0/candidate_v5.json``): candidate v4 with L, lever L for vocabulary misses (the irregular table and
concept map v2.1, frozen at 7558cbb), in the word plan: the lexical-miss read's decision arm R+P+L (``lexical_miss_read.selection``,
its bound ``timing_record``, the meaning pack read's ``compose_at``; reports/lexical_miss_confirm_rule.md). Switched on since
2026-12-29: the L-confirm verdict is pinned (``rc_translate.LC_VERDICT_SHA256``) and ``rc0`` names candidate v5. ``lmiss_switch``
switches it on only when the L-confirm verdict (adopted AND superior) and candidate v4's three verdicts hold; otherwise ``rc0`` falls
back to candidate v4 (then v3, v2, official), visibly; with the pin unset, candidate v5 would be refused and ``rc0`` candidate v4. Uses the synthetic world of
tests/test_rc0_candidate_v4.py (its candidate v4 and fixture verdicts in a DirectoryStore; no real verdict is read)."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import scripts.rc_translate as rc
from tests.test_rc_translate import official, write, world  # noqa: F401  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401
from tests.test_rc_translate_candidate import GATE_KEY, SECRET, W2B_KEY, cw, put  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v2 import TEXT, TIMED_KEY, load, tw  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v3 import TSTAR_KEY, t3  # noqa: F401  (fixture)
from tests.test_rc0_candidate_v4 import MP_KEY, SID, same_state, spec, t4  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_V5 = ROOT / "configs" / "rc0" / "candidate_v5.json"
LC_KEY, LCPLAN_KEY, LM_KEY = "l/lexical-miss-confirm/verdict.json", "l/lexical-miss-confirm/inputs/plan.json", "l/lexical-miss-read/verdict.json"


def committed():
    return json.loads(CANDIDATE_V5.read_text())


# ---- the committed configuration and its pins --------------------------------------------------------------------------

def test_the_committed_v5_is_v4_plus_l_with_the_reads_pins():
    import scripts.lexical_miss_confirm_read as LMC
    import scripts.lexical_miss_read as X
    import vocab_gate as G
    from signtranslator.generation import lexical_miss as L
    c, v4 = committed(), json.loads(rc.CANDIDATE_V4.read_text())
    assert rc.config_errors(c) == [] and rc.component_code_errors(c) == [] and rc.base_errors(c) == []
    assert rc.lmiss_base_errors(c) == [] and rc.mpack_base_errors(c) == [] and rc.mpack_base_errors(v4) == []
    assert c["status"] == "candidate" and c["name"] == "rc0-candidate-v5" and rc.is_lmiss(c) and rc.is_mpack(c)
    assert not rc.is_lmiss(v4) and not rc.is_official(c)
    assert {k for k in set(c) | set(v4) if c.get(k) != v4.get(k)} == {"name", "description", "sources", "lexical_miss"}
    assert rc.canonical_sha256(c) == rc.CANDIDATE_V5_CONFIG_SHA256 and rc.CONFIG_ALIASES["rc0-candidate-v5"] == CANDIDATE_V5
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.load_config(CANDIDATE_V5)
    # the pins are the reads' own constants and the stored objects' hashes
    assert rc.LC_VERDICT_KEY == f"{LMC.PREFIX}/verdict.json" and rc.LC_PLAN_KEY == f"{LMC.PREFIX}/inputs/plan.json"
    assert rc.LC_VERDICT_KIND == "lexical-miss-confirm-verdict" == f"{LMC.PROBE}-verdict"
    assert rc.LC_RULE_SHA256 == hashlib.sha256((ROOT / "reports" / "lexical_miss_confirm_rule.md").read_bytes()).hexdigest()
    assert rc.LC_FIRST_RULE_SHA256 == hashlib.sha256((ROOT / "reports" / "lexical_miss_rule.md").read_bytes()).hexdigest()
    assert rc.LC_FIRST_VERDICT_KEY == f"{X.PREFIX}/verdict.json" and rc.LC_FIRST_VERDICT_KIND == f"{X.PROBE}-verdict"
    assert rc.LC_DECISION == X.DECISION == ("R+P+L", "R+P") and rc.LC_FORM == X.ARM and X.SELECTION[X.ARM] == ("union", ("modality",), "any")
    assert rc.LC_FROZEN == LMC.FROZEN and all(hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h for f, h in rc.LC_FROZEN.items())
    assert rc.LC_CONCEPT_FILE == X.CONCEPT_FILE and Path(L.CONCEPT_FILE) == ROOT / rc.LC_CONCEPT_FILE
    assert rc.LC_CONCEPT_SHA256 == rc.LC_FROZEN[rc.LC_CONCEPT_FILE] and rc.LC_IRREGULAR_SHA256 == G.canonical_sha256(L.IRREGULAR)
    assert X.CANDIDATE_V4_SHA256 == rc.CANDIDATE_V4_CONFIG_SHA256 and rc.LC_OUTCOME.startswith("R+P+L passes")
    m = c["lexical_miss"]
    assert m == dict(rule="lexical_miss.map_misses", module=rc.LC_MODULE, form="R+P+L", targets="any", base_timing="tstar",
                     concept_map=dict(file=rc.LC_CONCEPT_FILE, sha256=rc.LC_CONCEPT_SHA256, tag="v2.1"),
                     irregular_sha256=rc.LC_IRREGULAR_SHA256,
                     base_candidate=dict(name="rc0-candidate-v4", sha256=rc.CANDIDATE_V4_CONFIG_SHA256),
                     read_plan=dict(key=rc.LC_PLAN_KEY, sha256=rc.LC_PLAN_SHA256),
                     verdict=dict(key=rc.LC_VERDICT_KEY, kind=rc.LC_VERDICT_KIND, declared_rule_sha256=rc.LC_RULE_SHA256,
                                  decision=["R+P+L", "R+P"]),
                     first_read=dict(key=rc.LC_FIRST_VERDICT_KEY, sha256=rc.LC_FIRST_VERDICT_SHA256, kind=rc.LC_FIRST_VERDICT_KIND,
                                     declared_rule_sha256=rc.LC_FIRST_RULE_SHA256))
    assert "sha256" not in m["verdict"]                 # the verdict's SHA-256 is pinned in code only (LC_VERDICT_SHA256)


# ---- v4 unchanged by default ----------------------------------------------------------------------------------------------

#: the stored L-confirm verdict (2026-12-29 10:35 UTC: adopted, superior), pinned in rc_translate
PINNED_LC_VERDICT = "70e997e42cda66151604de4ebf27a499003f69f3d2bec88ef96a1475227081a9"


def test_rc0_named_v5_until_v6_and_v4_is_unchanged_beside_it():
    """The L-confirm verdict is pinned: rc0 named candidate v5 from 2026-12-29 until the wrist freeze read's stage-B verdict was pinned
    (2026-12-30); it names candidate v6 now, whose first fallback is candidate v5 (tests/test_rc_translate_candidate_v6.py). Candidate v4
    and v5 are still reachable by name, with the files, pins, code and verdicts they shipped with."""
    assert rc.LC_VERDICT_SHA256 == PINNED_LC_VERDICT and rc.RC0_TARGET == rc.CANDIDATE_V6 and rc.CANDIDATE_V5 == CANDIDATE_V5
    assert rc.CONFIG_ALIASES["rc0"] == rc.CANDIDATE_V6 and rc.CONFIG_ALIASES["rc0-candidate-v5"] == CANDIDATE_V5
    assert rc.CONFIG_ALIASES["rc0-candidate-v4"] == rc.CANDIDATE_V4
    assert rc.parse_args(["x", "--out", "v.mp4"]).config == "rc0" and rc.config_path("rc0") == rc.CANDIDATE_V6
    assert rc.CANDIDATE_V4_CONFIG_SHA256 == "26539f4c7313dd884a51cdfa1827fa1a6d3466a38b7894e5cc3f20df31346b6b"
    assert rc.canonical_sha256(json.loads(rc.CANDIDATE_V4.read_text())) == rc.CANDIDATE_V4_CONFIG_SHA256
    assert rc.MP_CODE_PINS_SHA256 == "5f0b763a1dae0a563f408a1c40990e578813c90b78134395cf7640d95dc78149" and rc.mpack_code_misses() == []
    assert rc.MP_VERDICT_SHA256 == "47a4347e0e225da94cdea6094e7b0da397f82574b9f4034ca6d532b0b8b6c1bf"
    assert rc.lmiss_code_misses() == []
    v4, _ = rc.load_config(rc.CANDIDATE_V4, allow_candidate=True)
    assert not rc.is_lmiss(v4) and rc.pinned_candidate_sha256(v4) == rc.CANDIDATE_V4_CONFIG_SHA256


def test_the_committed_switch_read_found_v5_on_with_the_pinned_verdict():
    """``rc0_candidate_v5_check.py switch`` read the switch from R2 as translate does (this suite runs without R2 credentials):
    on, under the pinned verdict, config and code, every verdict of the chain on."""
    r = json.loads((ROOT / "reports" / "rc0_candidate_v5_switch.json").read_text())
    assert r["on"] is True and r["lc_verdict_sha256_pinned"] == rc.LC_VERDICT_SHA256 and r["rc0"] == "configs/rc0/candidate_v5.json"
    assert r["config_sha256"] == rc.CANDIDATE_V5_CONFIG_SHA256 and r["code_pins_sha256"] == rc.LC_CODE_PINS_SHA256 and r["code_misses"] == []
    assert [(x["key"], x["sha256"], x["on"]) for x in r["chain"]] == [
        (rc.LC_VERDICT_KEY, rc.LC_VERDICT_SHA256, True), (rc.MP_VERDICT_KEY, rc.MP_VERDICT_SHA256, True),
        (rc.TSTAR_VERDICT_KEY, rc.TSTAR_VERDICT_SHA256, True), (rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_SHA256, True)]
    assert r["plan_sha256"] == rc.LC_PLAN_SHA256


def test_unpinning_the_verdict_would_make_rc0_name_v4_again():
    """The module executed with ``LC_VERDICT_SHA256`` None names candidate v4 as rc0; with the stage-B verdict unpinned, candidate v5; as
    committed (both pinned) candidate v6."""
    src = (ROOT / "scripts" / "rc_translate.py").read_text()
    line = f'LC_VERDICT_SHA256: str | None = "{PINNED_LC_VERDICT}"\n'
    wf = f'WF_VERDICT_SHA256: str | None = "{rc.WF_VERDICT_SHA256}"\n'
    assert src.count(line) == 1 and src.count(wf) == 1
    for text, target in ((src, "candidate_v6.json"), (src.replace(line, "LC_VERDICT_SHA256: str | None = None\n"), "candidate_v4.json"),
                         (src.replace(wf, "WF_VERDICT_SHA256: str | None = None\n"), "candidate_v5.json")):
        ns = dict(__name__="rc_translate_probe", __file__=str(ROOT / "scripts" / "rc_translate.py"))
        exec(compile(text, "rc_probe", "exec"), ns)
        assert ns["CONFIG_ALIASES"]["rc0"].name == target and ns["RC0_TARGET"].name == target


def test_rc0_pointing_at_v4_runs_v4_and_never_reads_l(t4, monkeypatch, capsys):
    """Candidate v4 named directly (the world points rc0 at its v4) runs bit for bit as before, and L's switch is never read."""
    def no_l(*a, **k):
        raise AssertionError("L's switch is read only for candidate v5")
    monkeypatch.setattr(rc, "lmiss_switch", no_l)
    out = t4["tmp"] / "v4" / "s.state.npz"
    rc.main(["translate", TEXT, "--no-render", "--state-out", str(out), "--sample-id", SID, *t4["ccommon"]])
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["form"] == "rc0-candidate-v4-test" and "lexical_miss" not in rec and rec["meaning_pack"]["checked_against"]
    assert "fallback" not in rec["config"] and "L-confirm" not in json.dumps(rec)


# ---- the world with candidate v5 ------------------------------------------------------------------------------------------

def lc_base():
    return dict(timing="tstar", rc0=rc.CANDIDATE_V4_NAME, candidate_v4_sha256=rc.CANDIDATE_V4_CONFIG_SHA256,
                tstar_verdict=dict(key=rc.TSTAR_VERDICT_KEY, sha256=rc.TSTAR_VERDICT_SHA256),
                meaning_pack_verdict=dict(key=rc.MP_VERDICT_KEY, sha256=rc.MP_VERDICT_SHA256))


def lc_plan(t, **change):
    p = dict(kind="lexical-miss-confirm-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"],
             decision=["R+P+L", "R+P"], forms=["R+P", "R+P+L", "R+P+Lf"], finger=[5.0, 4], rc0_sha256=rc.CANDIDATE_V2_CONFIG_SHA256,
             rc0_switch=[rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_SHA256], candidate_sha256=rc.CANDIDATE_CONFIG_SHA256, nmm=False,
             meaning_guard=False, base_timing=lc_base(),
             gates=dict(v1=dict(key=GATE_KEY, sha256=t["gate_sha"]), v2=dict(key=rc.MP_GATE_V2_KEY, sha256=t["g2_sha"]),
                        union_fix_targets_sha256=t["union_sha"]),
             rule_constants=dict(ambiguous=["left"], candidate_v4_sha256=rc.CANDIDATE_V4_CONFIG_SHA256, cap_ratio=1.75,
                                 concept_map_sha256=rc.LC_CONCEPT_SHA256, concept_words=934, core_margin=.1, empty_density=1.2824,
                                 floor_fraction=.365, frozen=dict(rc.LC_FROZEN), irregular_sha256=rc.LC_IRREGULAR_SHA256,
                                 single_fraction=1., meaning_version="v2",
                                 selection={"R+P": ["union", ["modality"], None], "R+P+L": ["union", ["modality"], "any"],
                                            "R+P+Lf": ["union", ["modality"], "fix"]}))
    p.update(change)
    return p


def lc_verdict(t, **change):
    """A fixture L-confirm verdict that switches the world's v5 on (adopted and superior), with ``change`` applied (None deletes)."""
    v = dict(kind=rc.LC_VERDICT_KIND, declared_rule_sha256=rc.LC_RULE_SHA256, code_digest=rc.LC_CODE_DIGEST, void=False, adopted=True,
             decision=["R+P+L", "R+P"], base_timing=lc_base(), plan_sha256=t["lcplan_sha"],
             outcome="R+P+L passes the confirmation: L may join RC0 candidate v4 (non-inferior, superior on the duration-matched margin)",
             primary=dict(superior=True, passes=True, likelihood_margin=SECRET, wrist_guard=dict(passes=True)),
             headline=dict(superiority_claimed=True, difference=SECRET))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


@pytest.fixture
def t5(t4, monkeypatch):  # noqa: F811
    """t4's world (candidate v2, v3 and v4 switched on by fixture verdicts) with t4's v4 as the pinned candidate v4, candidate v5 built
    from it plus the committed v5's L component, a fixture first lexical-miss verdict and L-confirm plan, the L-confirm verdict pinned
    (as it will be once stored), and the aliases rc0 and rc0-candidate-v5 pointing at v5. ``install(payload)`` stores an L-confirm
    verdict and re-pins everything that names its hash."""
    t = dict(t4)
    monkeypatch.setattr(rc, "CANDIDATE_V4", t4["v4path"])
    monkeypatch.setattr(rc, "CANDIDATE_V4_NAME", t4["v4"]["name"])
    t["lm_sha"] = put(t4["store"], LM_KEY, dict(kind=rc.LC_FIRST_VERDICT_KIND, adopted=False, primary=dict(likelihood_margin=SECRET)))
    t["lcplan_sha"] = put(t4["store"], LCPLAN_KEY, lc_plan(t))
    for name, x in (("LC_VERDICT_KEY", LC_KEY), ("LC_PLAN_KEY", LCPLAN_KEY), ("LC_PLAN_SHA256", t["lcplan_sha"]),
                    ("LC_FIRST_VERDICT_KEY", LM_KEY), ("LC_FIRST_VERDICT_SHA256", t["lm_sha"])):
        monkeypatch.setattr(rc, name, x)
    v5 = copy.deepcopy(t4["v4"])
    v5.update(name="rc0-candidate-v5-test", lexical_miss=copy.deepcopy(committed()["lexical_miss"]))
    v5["lexical_miss"].update(base_candidate=dict(name=t4["v4"]["name"], sha256=rc.CANDIDATE_V4_CONFIG_SHA256),
                              read_plan=dict(key=LCPLAN_KEY, sha256=t["lcplan_sha"]),
                              first_read=dict(committed()["lexical_miss"]["first_read"], key=LM_KEY, sha256=t["lm_sha"]))
    v5["lexical_miss"]["verdict"].update(key=LC_KEY)
    path = t4["tmp"] / "candidate_v5.json"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v5": path, "rc0": path,
                                                                        "rc0-candidate-v4": t4["v4path"]}))

    def install(payload, config=None, pin=True):
        sha = put(t4["store"], LC_KEY, payload)
        c = copy.deepcopy(config or v5)
        monkeypatch.setattr(rc, "LC_VERDICT_SHA256", sha if pin else None)
        monkeypatch.setattr(rc, "CANDIDATE_V5_CONFIG_SHA256", rc.canonical_sha256(c))
        write(t4["tmp"], c, "candidate_v5.json")
        t["v5"] = c
        return c
    t.update(v5path=path, install=install)
    install(lc_verdict(t))
    return t


def run(t, text, name, *config):
    out = t["tmp"] / name / "s.state.npz"
    rc.main(["translate", text, "--no-render", "--state-out", str(out), *config, *t["ccommon"]])
    return out, json.loads(out.with_suffix(".json").read_text())


def test_switched_on_rc0_runs_v5_the_reads_r_plus_p_plus_l_bit_for_bit(t5, capsys):
    out, rec = run(t5, TEXT, "v5", "--sample-id", SID)                     # rc0, the four switches on
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["form"] == "rc0-candidate-v5-test" and printed.out.splitlines()[-1].endswith("\tform: rc0-candidate-v5-test")
    s = rec["config"]["switch"]
    assert s["on"] is True and s["mpack"]["on"] is True and s["mpack"]["tstar"]["on"] and s["mpack"]["tstar"]["timed"]["on"]
    assert s["sha256"] == rc.LC_VERDICT_SHA256 and "fallback" not in rec["config"]
    w = rec["warnings"][0]
    assert "switched on by the L-confirm read, meaning pack read, timing floor and cap read and timed vocabulary read verdicts" in w
    assert w.index(LC_KEY) < w.index(MP_KEY) < w.index(TSTAR_KEY) < w.index(TIMED_KEY)
    lm = rec["lexical_miss"]
    assert rec["selection"]["entries"] == ["cut", "onion", "half"] == lm["words"] == lm["base_words"] and not lm["changed"]
    assert lm["frames"] == lm["base_frames"] == rec["state"]["frames"] and lm["mapped_rows"] == []
    assert lm["checked_against"].startswith("meaning_pack_read.compose_at") and lm["base_timing"] == "tstar"
    assert not {"meaning_pack", "timing_floor_cap", "timed_vocabulary"} & set(rec)
    _, rec4 = run(t5, TEXT, "v4", "--config", "rc0-candidate-v4", "--sample-id", SID)
    assert rec4["state"]["sha256"] == rec["state"]["sha256"] and rec4["form"] == t5["v4"]["name"]


def test_when_l_changes_the_words_the_state_is_the_reads_composition(t5, monkeypatch):
    """The world's sentence has no vocabulary miss, so L's mapping is stood in for (``lexical_miss.map_misses``, which the lexical-miss
    read's selection calls: a mapped CUT after HALF): the plan, the frames (T*) and the state follow the read's R+P+L path, bit for bit."""
    import scripts.meaning_pack_read as MPR
    from signtranslator.generation import lexical_miss as L

    def mapped(rows, text, vocab, **k):
        return list(rows) + [dict(tokens=[], entry="cut", kind="fallback", via="concept", source="x", form="x")]
    monkeypatch.setattr(L, "map_misses", mapped)
    out, rec = run(t5, TEXT, "changed", "--sample-id", SID)
    lm = rec["lexical_miss"]
    assert rec["selection"]["entries"] == ["cut", "onion", "half", "cut"] == lm["words"] and lm["changed"]
    assert lm["base_words"] == ["cut", "onion", "half"] and lm["frames"] >= lm["base_frames"] >= lm["official_frames"]
    assert lm["mapped_rows"] == [dict(tokens=[], entry="cut", kind="fallback", via="concept", source="x", form="x")]
    config, _ = rc.load_config(t5["v5path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    b, res = rc.read_views(bundle)
    states, _ = rc.resolve_words(["cut", "onion", "half"], bundle, config, rc.open_store(spec(t5), t5["tmp"] / "work"),
                                 t5["tmp"] / "work", missing="generate", device="cpu")
    theirs, fp = MPR.compose_at(b, res, states, lm["words"], [None] * 4, lm["frames"], margin=.1, sample_id=SID)
    from signtranslator.generation.composition_v2 import finger_filter_state
    assert same_state(load(out, rec), finger_filter_state(theirs, 5.0, order=4)) and fp["cores"] == rec["plan"]["cores"]


# ---- refused without the verdict; the fallback chain ----------------------------------------------------------------------

def test_v5_is_refused_while_the_verdict_is_not_pinned(t5, capsys):
    t5["install"](lc_verdict(t5), pin=False)

    def no_store():
        raise AssertionError("refused before any switch or store is read")
    for spec_ in ("rc0-candidate-v5", str(t5["v5path"])):
        with pytest.raises(SystemExit, match=r"LC_VERDICT_SHA256 is not set"):
            rc.load_switched(spec_, allow_candidate=False, store_factory=no_store)
        with pytest.raises(SystemExit, match=r"LC_VERDICT_SHA256 is not set"):
            rc.load_switched(spec_, allow_candidate=False, store_factory=no_store, require_switch=True)
    with pytest.raises(SystemExit, match="LC_VERDICT_SHA256 is not set"):
        run(t5, TEXT, "refused", "--config", "rc0-candidate-v5")
    # the switch itself is off, whatever is stored, and says why; candidate v4's is read for the fallback
    s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "w"), t5["v5"], spec(t5))
    assert s["on"] is False and "not pinned in code yet (LC_VERDICT_SHA256)" in s["reason"] and s["mpack"]["on"] is True
    assert s["sha256"] is None                                            # the stored verdict is not read
    # --allow-candidate runs it as an unswitched candidate, and the record says so
    _, rec = run(t5, TEXT, "allowed", "--config", "rc0-candidate-v5", "--allow-candidate")
    assert rec["config"]["name"] == "rc0-candidate-v5-test" and "not adopted by a declared read" in rec["warnings"][0]


def test_an_altered_l_verdict_makes_rc0_fall_back_to_v4_visibly(t5, capsys):
    """The stored verdict's bytes changed after pinning (here: adopted and superior kept, one note added): its SHA-256 is no longer
    the pinned one, so rc0 runs candidate v4 and says why; the same for an altered verdict that says it is not superior."""
    pinned = rc.LC_VERDICT_SHA256
    put(t5["store"], LC_KEY, lc_verdict(t5, note="edited after pinning"))
    assert rc.LC_VERDICT_SHA256 == pinned
    out, rec = run(t5, TEXT, "altered", "--sample-id", SID)
    reason = "the stored L-confirm verdict is not the one pinned in code (LC_VERDICT_SHA256)"
    assert rec["form"] == f"{t5['v4']['name']} (FALLBACK: {reason})" and "Falling back to RC0 candidate v4" in capsys.readouterr().err
    assert rec["config"]["fallback"]["switch"]["sha256"] != pinned and "lexical_miss" not in rec
    t5["install"](lc_verdict(t5, primary=dict(superior=False, passes=True), headline=dict(superiority_claimed=False)))
    _, rec = run(t5, TEXT, "not-superior", "--sample-id", SID)
    assert rec["form"].startswith(f"{t5['v4']['name']} (FALLBACK: the L-confirm verdict is not superior")


def test_without_the_l_verdict_rc0_falls_back_to_v4_visibly(t5, capsys):
    (t5["tmp"] / "store" / LC_KEY).unlink()
    out, rec = run(t5, TEXT, "fallback-v4", "--sample-id", SID)
    printed = capsys.readouterr()
    reason = "no L-confirm verdict is stored"
    v4name = t5["v4"]["name"]
    assert rec["form"] == f"{v4name} (FALLBACK: {reason})"
    assert printed.out.splitlines()[-1] == f"{out}\tmeaning: {rec['meaning_guard']['summary']}\tform: {v4name} (FALLBACK: {reason})"
    assert f"rc0 (rc0-candidate-v5-test) is not switched on: {reason}" in printed.err
    assert "Falling back to RC0 candidate v4" in printed.err and "lever L (the irregular table and concept map v2.1) is off" in printed.err
    fb = rec["config"]["fallback"]
    assert fb["to"] == v4name and fb["path"] == str(t5["v4path"]) and fb["switch"]["on"] is False and fb["switch"]["mpack"]["on"]
    assert rec["config"]["switch"]["on"] is True and "lexical_miss" not in rec and rec["meaning_pack"]["checked_against"]
    _, rec4 = run(t5, TEXT, "v4", "--config", "rc0-candidate-v4", "--sample-id", SID)
    assert rec4["state"]["sha256"] == rec["state"]["sha256"]
    with pytest.raises(SystemExit, match="--require-switch: .* is not switched on: no L-confirm verdict"):
        run(t5, TEXT, "req", "--require-switch")
    with pytest.raises(SystemExit, match="switched on only by the L-confirm read's verdict"):
        run(t5, TEXT, "by-path", "--config", str(t5["v5path"]))


def test_without_the_meaning_pack_verdict_too_v5_falls_back_to_v3_then_v2_then_official(t5, capsys):
    (t5["tmp"] / "store" / MP_KEY).unlink()
    _, rec = run(t5, TEXT, "fallback-v3", "--sample-id", SID)
    err = capsys.readouterr().err
    assert rec["form"].startswith(f"{t5['v3']['name']} (FALLBACK: candidate v4's switch is off: no meaning pack verdict is stored")
    assert "candidate v4's switch is off too: no meaning pack verdict is stored" in err and "Falling back to RC0 candidate v3" in err
    assert rec["config"]["fallback"]["requested_name"] == "rc0-candidate-v5-test" and rec["config"]["fallback"]["to"] == t5["v3"]["name"]
    assert rec["timing_floor_cap"]["checked_against"] == "timing_floor_cap_read.compose_at"
    (t5["tmp"] / "store" / TSTAR_KEY).unlink()
    _, rec = run(t5, TEXT, "fallback-v2", "--sample-id", SID)
    err = capsys.readouterr().err
    assert rec["config"]["fallback"]["to"] == t5["v2"]["name"] and "lever L, the meaning pack and the timing floor and cap are off" in err
    (t5["tmp"] / "store" / TIMED_KEY).unlink()
    _, rec = run(t5, TEXT, "fallback-official", "--sample-id", SID)
    err = capsys.readouterr().err
    assert rec["config"]["fallback"]["to"] == "official" and "the meaning pack and lever L are off" in err
    assert not {"finger_filter", "timed_vocabulary", "timing_floor_cap", "meaning_pack", "lexical_miss"} & set(rec)


def test_if_v4_does_not_load_v5_falls_back_to_official_instead_of_stopping(t5, monkeypatch, capsys):
    """An edited candidate v3 file leaves candidate v4 without a base (it does not load) while candidate v5 still loads: rc0 then
    falls back, visibly, past candidate v4's whole chain to the official configuration with the meaning guard."""
    v3 = json.loads(t5["v3path"].read_text())
    v3["description"] += " (edited)"
    monkeypatch.setattr(rc, "CANDIDATE_V3", write(t5["tmp"], v3, "v3-edited.json"))
    with pytest.raises(SystemExit, match="has no base"):
        rc.load_config(t5["v4path"], allow_candidate=True)
    rc.load_config(t5["v5path"], allow_candidate=True)
    _, rec = run(t5, TEXT, "v4-broken", "--sample-id", SID)
    err = capsys.readouterr().err
    assert rec["form"].startswith("official (FALLBACK: candidate v4, the form L is built on, does not load")
    assert "candidate v4's switch is off too: candidate v4 does not load" in err and rec["config"]["fallback"]["to"] == "official"
    assert rec["meaning_guard"]["version"] == "meaning-trace-v1" and "lexical_miss" not in rec


def test_every_way_the_l_verdict_or_plan_can_fail_switches_it_off(t5, monkeypatch):
    cases = [(dict(void=True), "void"), (dict(void=None), "void"), (dict(adopted=False), "did not adopt"),
             (dict(adopted=None), "did not adopt"), (dict(adopted=1), "did not adopt"),
             (dict(primary=dict(superior=False, passes=True)), "not superior"), (dict(primary=None), "not superior"),
             (dict(primary=dict(superior=1)), "not superior"),
             (dict(headline=dict(superiority_claimed=False)), "not superior"), (dict(headline=None), "not superior"),
             (dict(decision=["R+P+Lf", "R+P"]), "decision"), (dict(decision=None), "decision"),
             (dict(outcome="R+P+L fails the confirmation: the base stays RC0 candidate v4"), "outcome"), (dict(outcome=None), "outcome"),
             (dict(base_timing=dict(lc_base(), timing="vt")), "not read on RC0 candidate v4"),
             (dict(base_timing=dict(lc_base(), candidate_v4_sha256="0" * 64)), "not read on RC0 candidate v4"),
             (dict(base_timing=dict(lc_base(), meaning_pack_verdict=dict(key=MP_KEY, sha256="0" * 64))), "not read on RC0 candidate v4"),
             (dict(base_timing=None), "not read on RC0 candidate v4"),
             (dict(kind="lexical-miss-read-verdict"), "not the declared"), (dict(declared_rule_sha256="0" * 64), "not the declared"),
             (dict(code_digest="0" * 64), "LC_CODE_DIGEST"), (dict(code_digest=None), "LC_CODE_DIGEST"),
             (dict(plan_sha256="0" * 64), "another plan"), (dict(plan_sha256=None), "another plan")]
    for k, (change, reason) in enumerate(cases):
        c = t5["install"](lc_verdict(t5, **change))
        s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / f"w{k}"), c, spec(t5))
        assert s["on"] is False and reason in s["reason"] and s["mpack"]["on"] is True, (change, s)
        assert SECRET not in json.dumps(s)
    # a stored verdict that is not the pinned one
    t5["install"](lc_verdict(t5))
    monkeypatch.setattr(rc, "LC_VERDICT_SHA256", "0" * 64)
    s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "wpin"), t5["v5"], spec(t5))
    assert s["on"] is False and "not the one pinned in code (LC_VERDICT_SHA256)" in s["reason"]
    # a void marker, the first read's verdict missing or other bytes
    c = t5["install"](lc_verdict(t5))
    put(t5["store"], "l/lexical-miss-confirm/void/x.json", dict(void=True))
    s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "wvoid"), c, spec(t5))
    assert s["on"] is False and "void marker" in s["reason"]
    (t5["tmp"] / "store" / "l/lexical-miss-confirm/void/x.json").unlink()
    put(t5["store"], LM_KEY, dict(kind="other"))
    s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "wfirst"), c, spec(t5))
    assert s["on"] is False and "lexical-miss read's verdict, which candidate v5 cites" in s["reason"]
    # not R2 (a cached or local copy is never read for the switch); the pinned store is a directory here, so only the name is checked
    s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "wstore"), c, "dir:/elsewhere")
    assert s["on"] is False and "only from" in s["reason"]


def test_a_cached_copy_of_the_l_verdict_is_never_read(t5):
    """The switch reads the stored object itself (``store.inner``): a good verdict left in the local object cache does not switch
    candidate v5 on when the store's object has changed under it (other bytes, or a void verdict)."""
    store = rc.open_store(spec(t5), t5["tmp"] / "wcache")
    assert rc.lmiss_switch(store, t5["v5"], spec(t5))["on"] is True
    store.get(LC_KEY)                                        # a cached copy of the good verdict now exists
    assert store._path(LC_KEY).exists()
    put(t5["store"], LC_KEY, lc_verdict(t5, note="changed in the store"))
    s = rc.lmiss_switch(store, t5["v5"], spec(t5))
    assert s["on"] is False and "not the one pinned in code (LC_VERDICT_SHA256)" in s["reason"]
    c = t5["install"](lc_verdict(t5, void=True))             # the pin follows the void verdict: it is read, and refused as void
    store.directory.joinpath(store._path(LC_KEY).name).write_bytes(json.dumps(lc_verdict(t5)).encode())
    s = rc.lmiss_switch(store, c, spec(t5))
    assert s["on"] is False and "void" in s["reason"]


def test_not_more_missing_is_a_multiset_inclusion():
    import scripts.rc0_candidate_v5_check as C
    assert C.not_more_missing([], []) and C.not_more_missing(["negation"], [])
    assert not C.not_more_missing([], ["modal"]) and not C.not_more_missing(["a"], ["b"])
    assert C.not_more_missing([{"type": "modal", "i": 2}, "a"], [{"i": 2, "type": "modal"}])
    assert not C.not_more_missing(["a"], ["a", "a"])


def test_every_plan_field_the_form_depends_on_switches_it_off(t5, monkeypatch):
    rule = lc_plan(t5)["rule_constants"]
    changes = [dict(finger=[1.9, 1]), dict(nmm=True), dict(smoke=True), dict(base="v1"), dict(rc0_sha256="0" * 64),
               dict(rc0_switch=[rc.TIMED_VERDICT_KEY, "0" * 64]), dict(candidate_sha256="0" * 64),
               dict(base_options=["--core-margin", "0.2"]), dict(base_options=[]), dict(decision=["R+P", "R+P+L"]),
               dict(kind="lexical-miss-read-plan"), dict(base_timing=dict(lc_base(), timing="vt")),
               dict(gates=dict(lc_plan(t5)["gates"], union_fix_targets_sha256="0" * 64)),
               *(dict(rule_constants=dict(rule, **{f: x})) for f, x in
                 (("cap_ratio", 2.), ("floor_fraction", .5), ("single_fraction", .365), ("core_margin", .2), ("empty_density", 1.3),
                  ("concept_map_sha256", "0" * 64), ("irregular_sha256", "0" * 64), ("candidate_v4_sha256", "0" * 64),
                  ("frozen", dict(rc.LC_FROZEN, **{rc.LC_MODULE: "0" * 64})),
                  ("selection", dict(rule["selection"], **{"R+P+L": ["union", ["modality"], "fix"]})),
                  ("selection", dict(rule["selection"], **{"R+P+L": ["v1", ["modality"], "any"]}))))]
    for k, change in enumerate(changes):
        sha = put(t5["store"], LCPLAN_KEY, lc_plan(t5, **change))
        monkeypatch.setattr(rc, "LC_PLAN_SHA256", sha)
        v5 = copy.deepcopy(t5["v5"])
        v5["lexical_miss"]["read_plan"]["sha256"] = sha
        c = t5["install"](lc_verdict(dict(t5, lcplan_sha=sha)), v5)
        s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / f"p{k}"), c, spec(t5))
        assert s["on"] is False and "form is not this configuration's" in s["reason"], (change, s)
    # the plan as fixtured switches it on (the loop's failures are each field's)
    sha = put(t5["store"], LCPLAN_KEY, lc_plan(t5))
    monkeypatch.setattr(rc, "LC_PLAN_SHA256", sha)
    v5 = copy.deepcopy(t5["v5"])
    v5["lexical_miss"]["read_plan"]["sha256"] = sha
    c = t5["install"](lc_verdict(dict(t5, lcplan_sha=sha)), v5)
    assert rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "pok"), c, spec(t5))["on"] is True


@pytest.mark.parametrize("change, message", [
    (lambda c: c["lexical_miss"].pop("first_read"), "lexical_miss: exactly"),
    (lambda c: c["lexical_miss"].update(rule="meaning_pack.pack_selection"), "lexical_miss: rule"),
    (lambda c: c["lexical_miss"].update(form="R+P+Lf"), "lexical_miss: form"),
    (lambda c: c["lexical_miss"].update(targets="fix"), "lexical_miss: form"),
    (lambda c: c["lexical_miss"].update(base_timing="vt"), "lexical_miss.base_timing"),
    (lambda c: c["lexical_miss"]["concept_map"].update(sha256="x"), "64 hex"),
    (lambda c: c["lexical_miss"].update(irregular_sha256="x"), "irregular_sha256: 64 hex"),
    (lambda c: c["lexical_miss"]["verdict"].update(decision=["R+P+Lf", "R+P"]), "lexical_miss.verdict.decision"),
    (lambda c: c["lexical_miss"]["verdict"].update(sha256="0" * 64), "lexical_miss.verdict: exactly"),
    (lambda c: c.pop("meaning_pack"), "lexical_miss joins candidate v4's form"),
])
def test_v5_component_errors(change, message):
    c = committed()
    change(c)
    errors = rc.config_errors(c)
    assert errors and any(message in e for e in errors), errors


@pytest.mark.parametrize("change, message", [
    (lambda c: c["lexical_miss"]["verdict"].update(key="elsewhere/verdict.json"), "LC_VERDICT_*"),
    (lambda c: c["lexical_miss"]["verdict"].update(declared_rule_sha256="0" * 64), "LC_VERDICT_*"),
    (lambda c: c["lexical_miss"]["first_read"].update(sha256="0" * 64), "LC_FIRST_*"),
    (lambda c: c["lexical_miss"]["read_plan"].update(sha256="0" * 64), "LC_PLAN_*"),
    (lambda c: c["lexical_miss"]["concept_map"].update(sha256="0" * 64), "LC_CONCEPT_*"),
    (lambda c: c["lexical_miss"]["concept_map"].update(tag="v2"), "LC_CONCEPT_*"),
    (lambda c: c["lexical_miss"].update(irregular_sha256="0" * 64), "LC_CONCEPT_*"),
    (lambda c: c["lexical_miss"]["base_candidate"].update(sha256="0" * 64), "CANDIDATE_V4_CONFIG_SHA256"),
])
def test_v5_code_pin_mutations_refuse_the_configuration(change, message, tmp_path):
    c = committed()
    change(c)
    assert rc.config_errors(c) == [] and any(message in e for e in rc.component_code_errors(c)), rc.component_code_errors(c)
    with pytest.raises(SystemExit, match=message.replace("*", r"\*")):
        rc.load_config(write(tmp_path, c), allow_candidate=True)


def test_v5_must_be_v4_plus_l_only(tmp_path, monkeypatch):
    for change in (lambda c: c["finger_filter"].update(hz=1.9, order=1), lambda c: c["meaning_pack"].update(form="R+P+S"),
                   lambda c: c["timing_floor_cap"]["constants"].update(cap_ratio=2.0), lambda c: c["meaning_guard"].update(on=False)):
        c = committed()
        change(c)
        assert any("candidate v4 plus L only" in e for e in rc.lmiss_base_errors(c)) or rc.config_errors(c), c
    v4 = json.loads(rc.CANDIDATE_V4.read_text())
    v4["description"] += " (edited)"
    monkeypatch.setattr(rc, "CANDIDATE_V4", write(tmp_path, v4, "v4.json"))
    assert any("has no base" in e for e in rc.lmiss_base_errors(committed()))
    with pytest.raises(SystemExit, match="has no base"):
        rc.load_config(CANDIDATE_V5, allow_candidate=True)


def test_the_alias_refuses_an_edited_v5(tmp_path, monkeypatch):
    c = committed()
    c["description"] += " (edited)"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v5": write(tmp_path, c, "edited_v5.json")}))

    def no_store():
        raise AssertionError("an edited file is refused before any switch is read")
    with pytest.raises(SystemExit, match=r"not the pinned candidate configuration \(CANDIDATE_V5_CONFIG_SHA256\)"):
        rc.load_switched("rc0-candidate-v5", allow_candidate=False, store_factory=no_store)


def test_switch_chain_lists_v5_then_v4_then_v3_then_v2():
    timed = dict(key="t")
    tstar = dict(key="s", timed=timed)
    mpack = dict(key="m", tstar=tstar)
    assert rc.switch_chain(dict(key="l", mpack=mpack)) == [dict(key="l", mpack=mpack), mpack, tstar, timed]


# ---- the code pins -------------------------------------------------------------------------------------------------------

def code_copy(root: Path) -> Path:
    for rel in rc.lmiss_code_pins():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes((ROOT / rel).read_bytes())
    return root


def test_the_plan_paths_code_is_the_code_the_l_confirm_read_ran(tmp_path):
    pins = rc.lmiss_code_pins()
    assert rc.lmiss_code_misses() == [] and rc.LC_CODE_COMMIT == "c5bf8d6" and len(pins) == 185
    assert hashlib.sha256(rc.LC_CODE_PINS.read_bytes()).hexdigest() == rc.LC_CODE_PINS_SHA256
    body = json.loads(rc.LC_CODE_PINS.read_text())
    assert body["code_digest"] == rc.LC_CODE_DIGEST and body["commit"] == "c5bf8d6" and "scripts/rc_translate.py" not in pins
    assert set(rc.LC_FROZEN) <= set(pins) and all(pins[f] == h for f, h in rc.LC_FROZEN.items())
    assert {"scripts/lexical_miss_read.py", "signtranslator/generation/concept_map_v2.json",
            "signtranslator/eval/content_lexicon.json"} <= set(pins)          # data files the plan path opens are pinned too
    v4 = rc.mpack_code_pins()                                          # candidate v4's 177 files, the same bytes
    assert set(v4) <= set(pins) and all(pins[f] == v4[f] for f in v4)
    root = code_copy(tmp_path / "code")
    assert rc.lmiss_code_misses(root) == []
    lex = root / "signtranslator/eval/content_lexicon.json"
    lex.write_bytes(lex.read_bytes() + b" ")
    assert rc.lmiss_code_misses(root) == ["signtranslator/eval/content_lexicon.json"]
    lex.write_bytes((ROOT / "signtranslator/eval/content_lexicon.json").read_bytes())
    cm = root / rc.LC_CONCEPT_FILE
    cm.write_text(cm.read_text().replace('"community"', '"kommunity"', 1))
    assert rc.lmiss_code_misses(root) == [rc.LC_CONCEPT_FILE]
    (root / rc.LC_MODULE).write_text("def broken(:\n")
    (root / "scripts/lexical_miss_read.py").unlink()
    assert sorted(rc.lmiss_code_misses(root)) == sorted([rc.LC_CONCEPT_FILE, rc.LC_MODULE, "scripts/lexical_miss_read.py"])


def test_the_v5_pins_file_is_itself_pinned(tmp_path, monkeypatch):
    edited = tmp_path / "pins.json"
    edited.write_bytes(rc.LC_CODE_PINS.read_bytes().replace(b'"commit": "c5bf8d6"', b'"commit": "c5bf8d7"'))
    monkeypatch.setattr(rc, "LC_CODE_PINS", edited)
    with pytest.raises(ValueError, match="LC_CODE_PINS_SHA256"):
        rc.lmiss_code_pins()
    assert rc.lmiss_code_misses() == ["pins.json (not the code pins pinned in code (LC_CODE_PINS_SHA256))"]


def test_every_v5_pinned_hash_is_the_files_hash_at_the_l_confirm_commit():
    import shutil
    import subprocess
    if shutil.which("git") is None or subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{rc.LC_CODE_COMMIT}^{{commit}}"],
                                                     capture_output=True).returncode != 0:
        pytest.skip(f"git or commit {rc.LC_CODE_COMMIT} not available here")
    wrong = []
    for rel, sha in rc.lmiss_code_pins().items():
        out = subprocess.run(["git", "-C", str(ROOT), "show", f"{rc.LC_CODE_COMMIT}:{rel}"], capture_output=True)
        if out.returncode != 0 or hashlib.sha256(out.stdout).hexdigest() != sha:
            wrong.append(rel)
    assert wrong == []


def test_the_closure_script_edits_apply_and_record_opened_files():
    """``lmiss_code_closure`` refuses to run if an edit of ``_CLOSURE_SCRIPT`` no longer applies (a silent no-op would pin
    candidate v4's closure instead of v5's), and its audit hook records opened data files."""
    assert all(rc._CLOSURE_SCRIPT.count(old) == 1 for old, _ in rc._LC_CLOSURE_EDITS)
    assert any("addaudithook" in new for _, new in rc._LC_CLOSURE_EDITS)


def test_the_v5_pinned_files_are_the_plan_paths_import_closure_plus_the_frozen_lever(t5):
    _, rec = run(t5, TEXT, "closure", "--sample-id", SID)
    got = set(rc.lmiss_code_closure(Path(rec["bundle"]["path"]), t5["v5path"])) | set(rc.LC_FROZEN)
    pins = set(rc.lmiss_code_pins())
    assert got == pins, (sorted(got - pins), sorted(pins - got))


def test_an_edited_concept_map_switches_v5_off_and_rc0_falls_back_to_v4_visibly(t5, tmp_path, monkeypatch, capsys):
    root = code_copy(tmp_path / "code")
    cm = root / rc.LC_CONCEPT_FILE
    cm.write_text(cm.read_text().replace('"community"', '"kommunity"', 1))
    monkeypatch.setattr(rc, "LC_CODE_ROOT", root)
    s = rc.lmiss_switch(rc.open_store(spec(t5), t5["tmp"] / "wc"), t5["v5"], spec(t5))
    assert s["on"] is False and s["mpack"]["on"] is True and "not the code the L-confirm read ran" in s["reason"]
    assert "concept_map_v2.json" in s["reason"] and s["sha256"] is None
    _, rec = run(t5, TEXT, "edited-map", "--sample-id", SID)
    assert rec["form"].startswith(f"{t5['v4']['name']} (FALLBACK: the lever's code is not the code the L-confirm read ran")
    assert "Falling back to RC0 candidate v4" in capsys.readouterr().err and "lexical_miss" not in rec
    with pytest.raises(SystemExit, match="--require-switch: .* the lever's code"):
        run(t5, TEXT, "edited-map-req", "--require-switch")


def test_a_concept_map_changed_after_the_bundle_is_refused_when_the_bundle_is_built(t5, monkeypatch):
    from signtranslator.generation import lexical_miss as L
    c = copy.deepcopy(t5["v5"])
    c["lexical_miss"]["concept_map"]["sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="not lever L's frozen concept map"):
        rc.lmiss_bundle(c)
    monkeypatch.setattr(L, "IRREGULAR", dict(L.IRREGULAR, went="come"))
    with pytest.raises(SystemExit, match="irregular table here is not lever L's"):
        rc.lmiss_bundle(t5["v5"])


def test_the_r_plus_p_plus_l_composition_is_refused_when_it_differs_from_the_reads(t5, monkeypatch):
    import numpy as np
    import meaning_pack_read as MPR              # the module rc_translate imports (scripts/ on its path)
    real = MPR.compose_at

    def shifted(*a, **k):
        from dataclasses import replace
        state, fp = real(*a, **k)
        name, ch = next((n, c) for n, c in state.channels.items() if c.valid.any())
        values = np.array(ch.values, copy=True)
        values[tuple(np.argwhere(ch.valid)[0])] += 1e-3
        return replace(state, channels=dict(state.channels, **{name: replace(ch, values=values)})), fp
    monkeypatch.setattr(MPR, "compose_at", shifted)
    with pytest.raises(SystemExit, match="R\\+P\\+L composition differs from the lexical-miss read's"):
        run(t5, TEXT, "refused")
    assert not (t5["tmp"] / "refused" / "s.state.npz").exists()
    monkeypatch.setattr(MPR, "compose_at", lambda *a, **k: (lambda s, fp: (s, dict(fp, cores=[c + 1 for c in fp["cores"]])))(*real(*a, **k)))
    with pytest.raises(SystemExit, match="R\\+P\\+L composition's cores are not the read's"):
        run(t5, TEXT, "refused-cores")


def test_lmiss_form_refuses_a_base_that_is_not_v4s(t5, monkeypatch):
    _, rec = run(t5, TEXT, "base", "--sample-id", SID)
    config, _ = rc.load_config(t5["v5path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    real = rc.mpack_form
    monkeypatch.setattr(rc, "mpack_form", lambda *a, **k: dict(real(*a, **k), frames=1))
    with pytest.raises(SystemExit, match="is not candidate v4's form"):
        rc.lmiss_form(bundle, config, TEXT, rc.plan_text(bundle, TEXT))
    monkeypatch.setattr(rc, "mpack_form", real)
    with pytest.raises(SystemExit, match="L needs candidate v5's bundle"):
        rc.lmiss_form(rc.without_lmiss(bundle), config, TEXT, rc.plan_text(bundle, TEXT))


def test_the_bound_read_is_restored_after_each_plan(t5):
    import scripts.meaning_pack_read as MPR_s
    import meaning_pack_read as MPR
    before = (MPR.FORMS, MPR.BASE, MPR.ARM, MPR.selection, MPR.PREFIX)
    _, rec = run(t5, TEXT, "restore", "--sample-id", SID)
    assert (MPR.FORMS, MPR.BASE, MPR.ARM, MPR.selection, MPR.PREFIX) == before and MPR.ARM == "R+P" and MPR_s.ARM == "R+P"


# ---- the golden, the demo golden, the ledger row -------------------------------------------------------------------------

GOLDEN = ROOT / "reports" / "rc0_candidate_v5_golden.json"


def test_the_v5_golden_holds_ids_and_hashes_of_every_stored_sentence():
    import scripts.rc0_candidate_v5_check as C
    g = json.loads(GOLDEN.read_text())
    assert g["kind"] == C.GOLDEN_KIND and g["form"] == "R+P+L" and g["timing"] == "tstar"
    assert g["entries"] == dict(key=C.ENTRIES[0], sha256=C.ENTRIES[1]) and g["sentences"] == len(g["rows"]) == 2216
    assert g["changed"] == 944 and g["rows_sha256"] == hashlib.sha256(json.dumps(g["rows"]).encode()).hexdigest()
    assert set(g) == {"kind", "form", "timing", "entries", "sentences", "rows_sha256", "rows", "changed", "note"}     # no text
    assert C.ENTRIES[0].startswith(C.PREFIX + "/") and C.PREFIX == rc.LC_PLAN_KEY.rsplit("/", 2)[0]


def test_v5s_plan_path_reproduced_the_golden_of_every_stored_sentence_on_the_pinned_code():
    g = json.loads(GOLDEN.read_text())
    v = json.loads((ROOT / "reports" / "rc0_candidate_v5_golden_verify.json").read_text())
    assert v["passed"] is True and v["same_ids"] is True and v["differ"] == [] and v["sentences"] == v["identical"] == 2216
    assert v["golden_sha256"] == hashlib.sha256(GOLDEN.read_bytes()).hexdigest() and v["recomputed_rows_sha256"] == g["rows_sha256"]
    assert v["l_changed"] == 944 and v["code_sha256"] == rc.lmiss_code_pins() and v["code_pins_sha256"] == rc.LC_CODE_PINS_SHA256


def test_the_demo_golden():
    d = json.loads((ROOT / "reports" / "rc0_candidate_v5_demo_golden.json").read_text())
    rows = {r["id"]: r for r in d["rows"]}
    assert d["sentences"] == 24 and d["all_bases_v4"] and d["no_critical_lost"] and d["code_pinned"] and d["switched"] is False
    usual = [r for r in d["rows"] if not r["id"].startswith("l-")]
    assert len(usual) == 18 and not any(r["l_changes"] for r in usual)            # L changes none of the usual demo sentences
    assert all(r["v5"]["words"] == r["v4"]["words"] and r["v5"]["frames"] == r["v4"]["frames"] for r in usual)
    assert rows["v1-03"]["v5"]["words"] == ["she", "cannot", "come", "party", "tonight"]
    assert rows["l-1"]["v4"]["words"] == ["dinner"] and rows["l-1"]["v5"]["words"] == ["say", "make", "dinner"]
    assert [(m["source"], m["entry"], m["via"]) for m in rows["l-2"]["v5"]["mapped"]] == [("told", "tell", "irregular"),
                                                                                        ("conference", "meeting", "concept")]
    assert d["l_changed"] == 6 and all(r["l_changes"] for r in d["rows"] if r["id"].startswith("l-"))


def test_the_ledger_row_for_l(monkeypatch):
    """``ledger_with_l`` appends L's row computed as every other row is (primary wrist means, arm − base), only for the pinned
    verdict's bytes; the committed ledger (in the L-confirm read's code digest) is not touched."""
    import scripts.rc0_candidate_v5_check as C
    import wrist_guard_history as H

    def verdict(arm, base, **extra):
        side = lambda x: dict(pooled=x, left=x + .07, right=x - .07)                     # noqa: E731
        return json.dumps(dict(primary=dict(wrist=dict(arm=dict(raw=side(arm)), base=dict(raw=side(base)), passes=False), **extra)),
                          sort_keys=True).encode()
    raws = {key: verdict(1.6, 1.65) for _, key, _, _ in H.ADOPTED}
    monkeypatch.setattr(H, "ADOPTED", tuple((n, k, hashlib.sha256(raws[k]).hexdigest(), d) for n, k, _, d in H.ADOPTED))
    lc = verdict(1.62, 1.60, wrist_guard=dict(passes=True))
    with pytest.raises(SystemExit, match="not pinned"):
        C.ledger_with_l(raws, lc)
    monkeypatch.setattr(rc, "LC_VERDICT_SHA256", hashlib.sha256(lc).hexdigest())
    before = (ROOT / "reports" / "wrist_drift_ledger.json").read_bytes()
    out = C.ledger_with_l(raws, lc)
    row = out["rows"][-1]
    assert row["lever"] == C.L_LEVER and row["verdict"] == rc.LC_VERDICT_SHA256 and row["decision"] == ["R+P+L", "R+P"]
    assert row["change"] == dict(pooled=.02, left=.02, right=.02) and row["guard_passed"] is True and row["floor_passed"] is False
    adopted_with_wrist = sum(d is not None for _, _, _, d in H.ADOPTED)
    assert out["cumulative"]["pooled"] == pytest.approx(-.05 * adopted_with_wrist + .02)
    assert len(out["rows"]) == len(H.ADOPTED) + 1 and H.ADOPTED[-1][0] != C.L_LEVER                   # restored
    assert (ROOT / "reports" / "wrist_drift_ledger.json").read_bytes() == before
