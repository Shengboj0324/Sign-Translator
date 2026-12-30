"""RC0 candidate v4 (``configs/rc0/candidate_v4.json``): candidate v3 (official + F + V's words timed by T* + the meaning
guard) with P, the meaning pack's modality mapping with its inability (CANNOT) fallback, in the word plan: the meaning pack
read's decision arm R+P (``meaning_pack_read.selection``, ``timing_record``, ``compose_at``; reports/meaning_pack_rule.md).
Switched on only when the meaning pack verdict and candidate v3's two verdicts, all pinned in code, switch it on
(``rc_translate.mpack_switch``); ``--config rc0`` (translate's default) and ``--config rc0-candidate-v4`` otherwise fall back
to candidate v3, candidate v2 or the official configuration with the meaning guard, visibly. Uses the synthetic world of
tests/test_rc_translate.py with tests/test_rc_translate_candidate_v3.py's candidate v3 and fixture verdicts in its
DirectoryStore (no real verdict is read); the plan's identity with the read's R+P path is also checked on a synthetic
vocabulary that holds the modal signs."""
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
from tests.test_rc_translate_candidate_v2 import TEXT, TIMED_KEY, load, tw  # noqa: F401  (fixture)
from tests.test_rc_translate_candidate_v3 import TSTAR_KEY, t3  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_V4 = ROOT / "configs" / "rc0" / "candidate_v4.json"
#: the stored meaning pack verdict of 2026-12-26, the read's plan, its rule, gate v2 and the union, pinned in rc_translate
PINNED_VERDICT = "47a4347e0e225da94cdea6094e7b0da397f82574b9f4034ca6d532b0b8b6c1bf"
PINNED_PLAN = "e02173b3371efe02779804516ebb5f4d1530cf568bfc7f289993b9bbef8bf6ee"
PINNED_RULE = "2d75c63009ca7e2050cb8cffe70e0e8dee8d4af023face6f51b2b380dc759c0e"
PINNED_GATE_V2 = "d607ff8d572000b40988e6ac3bd65d4ebd25b771a66e6ec9201f7718d4d3f35b"
PINNED_UNION = "1c28a9ea66f86b2bee47581884462bf0ceadd65555bee6ca0119ae182dbe26aa"
MP_KEY, MPLAN_KEY, G2_KEY = "m/meaning-pack-read/verdict.json", "m/meaning-pack-read/inputs/plan.json", "v/vocab-gate-v2/gate.json"


def committed():
    return json.loads(CANDIDATE_V4.read_text())


# ---- the committed configuration ------------------------------------------------------------------------------------

def test_the_committed_v4_is_v3_plus_p_with_the_reads_pins():
    import scripts.meaning_pack_read as MPR
    import scripts.modality_read as M
    import scripts.vocab_gate_v2 as G2
    from signtranslator.generation import meaning_pack as MP
    c, v3 = committed(), json.loads(rc.CANDIDATE_V3.read_text())
    assert rc.config_errors(c) == [] and rc.component_code_errors(c) == [] and rc.base_errors(c) == []
    assert rc.mpack_base_errors(c) == [] and rc.tstar_base_errors(c) == [] and rc.tstar_base_errors(v3) == []
    assert c["status"] == "candidate" and c["name"] == "rc0-candidate-v4" and rc.is_mpack(c) and rc.is_tstar(c)
    assert not rc.is_mpack(v3) and not rc.is_official(c)
    assert {k for k in set(c) | set(v3) if c.get(k) != v3.get(k)} == {"name", "description", "sources", "meaning_pack"}
    assert rc.canonical_sha256(c) == rc.CANDIDATE_V4_CONFIG_SHA256
    assert rc.CONFIG_ALIASES["rc0-candidate-v4"] == CANDIDATE_V4 == rc.CANDIDATE_V4      # rc0 names candidate v5 since 2026-12-29
    assert rc.CONFIG_ALIASES["rc0-candidate-v3"] == rc.CANDIDATE_V3 and rc.CONFIG_ALIASES["rc0-official"] == rc.DEFAULT_CONFIG
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.load_config(CANDIDATE_V4)
    # the pins are the read's own constants and the stored objects' hashes
    assert rc.MP_VERDICT_KEY == f"{MPR.PREFIX}/verdict.json" and rc.MP_VERDICT_KIND == f"{MPR.PROBE}-verdict"
    assert rc.MP_PLAN_KEY == f"{MPR.PREFIX}/inputs/plan.json" and rc.MP_DECISION == MPR.DECISION and rc.MP_FORM == MPR.ARM
    assert rc.MP_ON == MPR.P_COMPONENTS == ("modality",) and set(rc.MP_ON + rc.MP_OFF) == set(MP.COMPONENTS)
    assert MPR.SELECTION[MPR.ARM] == ("union", rc.MP_ON)
    assert rc.MP_RULE_SHA256 == PINNED_RULE == hashlib.sha256((ROOT / "reports" / "meaning_pack_rule.md").read_bytes()).hexdigest()
    assert rc.MP_VERDICT_SHA256 == PINNED_VERDICT and rc.MP_PLAN_SHA256 == PINNED_PLAN
    assert (rc.MP_GATE_V2_KEY, rc.MP_GATE_V2_SHA256) == M.GATE_V2 == (G2.GATE_KEY, PINNED_GATE_V2) and rc.MP_GATE_V2_KIND == G2.PROBE
    assert rc.MP_UNION_SHA256 == PINNED_UNION
    assert MPR.TSTAR_RULE_SHA256 == rc.TSTAR_RULE_SHA256 and MPR.TSTAR_VERDICT_KEY == rc.TSTAR_VERDICT_KEY
    assert MPR.RC0_SHA256 == rc.CANDIDATE_V2_CONFIG_SHA256 and M.CANDIDATE_SHA256 == rc.CANDIDATE_CONFIG_SHA256
    m = c["meaning_pack"]
    assert m == dict(rule="meaning_pack.pack_selection", module=rc.MP_MODULE, form="R+P", components=["modality"],
                     off=["clock", "names"], base_timing="tstar",
                     fix_targets=dict(gate_v2=dict(key=G2.GATE_KEY, sha256=PINNED_GATE_V2, kind="vocab-gate-v2"),
                                      union_sha256=PINNED_UNION),
                     base_candidate=dict(name="rc0-candidate-v3", sha256=rc.CANDIDATE_V3_CONFIG_SHA256),
                     read_plan=dict(key=rc.MP_PLAN_KEY, sha256=PINNED_PLAN),
                     verdict=dict(key=rc.MP_VERDICT_KEY, sha256=PINNED_VERDICT, kind=rc.MP_VERDICT_KIND,
                                  declared_rule_sha256=PINNED_RULE, decision=["R+P", "R"]))
    assert (ROOT / rc.MP_MODULE).exists() and m["form"] in MPR.FORMS
    # candidate v3, v2, v1 and the official configuration are unchanged
    assert rc.CANDIDATE_V3_CONFIG_SHA256 == "63d65aed95212cd40a7a31328cd4f51d518fe2236a3056fb2c2afc9c9ed3caf8" == rc.canonical_sha256(v3)
    assert rc.CANDIDATE_V2_CONFIG_SHA256 == rc.canonical_sha256(json.loads(rc.CANDIDATE_V2.read_text()))
    assert rc.CANDIDATE_CONFIG_SHA256 == rc.canonical_sha256(json.loads(rc.CANDIDATE_V1.read_text()))
    assert rc.OFFICIAL_CONFIG_SHA256 == rc.canonical_sha256(official())
    assert rc.TSTAR_VERDICT_SHA256 == "2a86ab5669fe62e800573e7e5f936937a478f7bc496bfe5403c338b05a80ecfe"


def test_translate_defaults_to_rc0_which_named_v4_until_v5():
    """rc0 named candidate v4 from 2026-12-26 until the L-confirm verdict was pinned (2026-12-29); it names candidate v5 now and
    candidate v4 is its first fallback (tests/test_rc0_candidate_v5.py)."""
    assert rc.parse_args(["x", "--out", "v.mp4"]).config == rc.RC0_ALIAS == "rc0"
    assert rc.config_path("rc0") == rc.CANDIDATE_V6                                                   # since 2026-12-30
    assert rc.config_path("rc0-candidate-v4") == rc.CANDIDATE_V4 and rc.config_path("rc0-candidate-v3") == rc.CANDIDATE_V3


@pytest.mark.parametrize("change, message", [
    (lambda c: c["meaning_pack"].pop("verdict"), "meaning_pack: exactly"),
    (lambda c: c["meaning_pack"].update(rule="vocabulary_expansion.expanded_selection"), "meaning_pack: rule"),
    (lambda c: c["meaning_pack"].update(module="elsewhere.py"), "meaning_pack: rule"),
    (lambda c: c["meaning_pack"].update(form="R+P+S"), "meaning_pack.form"),
    (lambda c: c["meaning_pack"].update(components=["modality", "clock"]), "components ['modality'] on"),
    (lambda c: c["meaning_pack"].update(components=["modality", "names"], off=["clock"]), "components ['modality'] on"),
    (lambda c: c["meaning_pack"].update(off=[]), "components ['modality'] on"),
    (lambda c: c["meaning_pack"].update(base_timing="vt"), "meaning_pack.base_timing"),
    (lambda c: c["meaning_pack"]["fix_targets"].pop("union_sha256"), "meaning_pack.fix_targets: exactly"),
    (lambda c: c["meaning_pack"]["fix_targets"].update(union_sha256="x"), "union_sha256: 64 hex"),
    (lambda c: c["meaning_pack"]["fix_targets"]["gate_v2"].update(sha256="0" * 63), "64 hex"),
    (lambda c: c["meaning_pack"]["base_candidate"].update(sha256="x"), "64 hex"),
    (lambda c: c["meaning_pack"]["read_plan"].update(sha256="0" * 63), "64 hex"),
    (lambda c: c["meaning_pack"]["verdict"].update(decision=["R+P+S", "R"]), "meaning_pack.verdict.decision"),
    (lambda c: c["meaning_pack"]["verdict"].pop("kind"), "meaning_pack.verdict: exactly"),
    (lambda c: c.pop("timing_floor_cap"), "joins candidate v3's form"),
    (lambda c: c["switch"].update(kind="stacked-read-verdict"), "joins candidate v3's form"),
])
def test_v4_component_errors(change, message):
    c = committed()
    change(c)
    errors = rc.config_errors(c)
    assert errors and any(message in e for e in errors), errors


@pytest.mark.parametrize("change, message", [
    (lambda c: c["meaning_pack"]["verdict"].update(sha256="0" * 64), "MP_VERDICT_*"),
    (lambda c: c["meaning_pack"]["verdict"].update(key="elsewhere/verdict.json"), "MP_VERDICT_*"),
    (lambda c: c["meaning_pack"]["verdict"].update(declared_rule_sha256="0" * 64), "MP_VERDICT_*"),
    (lambda c: c["meaning_pack"]["verdict"].update(kind="other-verdict"), "MP_VERDICT_*"),
    (lambda c: c["meaning_pack"]["read_plan"].update(sha256="0" * 64), "MP_PLAN_*"),
    (lambda c: c["meaning_pack"]["fix_targets"]["gate_v2"].update(sha256="0" * 64), "MP_GATE_V2_*"),
    (lambda c: c["meaning_pack"]["fix_targets"].update(union_sha256="0" * 64), "MP_UNION_SHA256"),
    (lambda c: c["meaning_pack"]["base_candidate"].update(sha256="0" * 64), "CANDIDATE_V3_CONFIG_SHA256"),
    (lambda c: c["meaning_pack"]["base_candidate"].update(name="rc0-candidate-v2"), "CANDIDATE_V3_CONFIG_SHA256"),
])
def test_v4_code_pin_mutations_refuse_the_configuration(change, message, tmp_path):
    c = committed()
    change(c)
    assert rc.config_errors(c) == [] and any(message in e for e in rc.component_code_errors(c)), rc.component_code_errors(c)
    with pytest.raises(SystemExit, match=message.replace("*", r"\*")):
        rc.load_config(write(tmp_path, c), allow_candidate=True)


def test_v4_must_be_v3_plus_p_only(tmp_path, monkeypatch):
    for change in (lambda c: c["finger_filter"].update(hz=1.9, order=1),
                   lambda c: c["meaning_guard"].update(on=False),
                   lambda c: c["timing_floor_cap"]["constants"].update(cap_ratio=2.0),
                   lambda c: c["timed_vocabulary"].update(empty_density=1.3),
                   lambda c: c["vocabulary_gate"].update(sha256="0" * 64)):
        c = committed()
        change(c)
        assert any("candidate v3 plus P only" in e for e in rc.mpack_base_errors(c)), c
    # an edited candidate v3 file leaves candidate v4 without a base
    v3 = json.loads(rc.CANDIDATE_V3.read_text())
    v3["description"] += " (edited)"
    monkeypatch.setattr(rc, "CANDIDATE_V3", write(tmp_path, v3, "v3.json"))
    assert any("has no base" in e for e in rc.mpack_base_errors(committed()))
    with pytest.raises(SystemExit, match="has no base"):
        rc.load_config(CANDIDATE_V4, allow_candidate=True)


def test_the_committed_alias_refuses_an_edited_v4(tmp_path, monkeypatch):
    c = committed()
    c["description"] += " (edited)"
    path = write(tmp_path, c, "edited_v4.json")
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, rc0=path))

    def no_store():
        raise AssertionError("an edited file is refused before any switch is read")
    with pytest.raises(SystemExit, match=r"not the pinned candidate configuration \(CANDIDATE_V4_CONFIG_SHA256\)"):
        rc.load_switched("rc0", allow_candidate=False, store_factory=no_store)


# ---- the plan: the read's R+P path, on a synthetic vocabulary that holds the modal signs ------------------------------

VOCAB = dict({w: .5 for w in ("she cannot come party tonight not we wait for hour future must should maybe will go bus leave "
                              "seven any money true it you eat help laugh see sauce burn time my brother live in").split()},
             **{c: .3 for c in "abcdefghijklmnopqrstuvwxyz"})          # every letter: a name could be spelled (S), if S ran
V1_TARGETS = ["cannot", "come", "future", "maybe", "not", "seven", "should", "time"]   # TIME and SEVEN: a clock time could map (C)
UNION = sorted(V1_TARGETS + ["must"])
#: sentences the report-only components would change: P must leave them as R+P (clock and names off)
CLOCK, NAME = "The bus leaves at 7 o'clock.", "My brother lives in Chicago."
SENTENCES = ("She can't come to the party tonight.", "We will have to wait for an hour.", "I don't have any money.",
             "It can't be true.", "You must go.", "I can't help laughing.", "Can't you see?", "The sauce couldn't burn.",
             "You should eat.", "We will go.", "She couldn't come.", CLOCK, NAME)


def synthetic_bundles():
    exp = dict(gate_key="g", gate_sha256="0" * 64, contractions=True, digits=True, fix_targets=list(V1_TARGETS), extra_vocab={})
    v3 = dict(vocabulary=dict(VOCAB), expansion=exp)
    return v3, dict(v3, meaning_pack=dict(components=["modality"], fix_targets=list(UNION)))


@pytest.mark.parametrize("text", SENTENCES)
def test_the_v4_plan_is_the_reads_r_plus_p_selection(text):
    import scripts.meaning_pack_read as MPR
    from signtranslator.generation import meaning_pack as MP
    from signtranslator.generation.vocabulary_expansion import expanded_selection, words_and_groups
    v3, v4 = synthetic_bundles()
    plan, plan3 = rc.plan_text(v4, text), rc.plan_text(v3, text)
    a = dict(contractions=True, digits=True, fix_targets=frozenset(V1_TARGETS), extra_vocab=None)
    union = dict(a, fix_targets=frozenset(UNION))
    res = dict(r10=dict(VOCAB), vocab=dict(VOCAB), options={"O": None, "A": a}, pack_options={"v1": dict(a), "union": union})
    rows, words, groups = MPR.selection(text, res, MPR.ARM)                          # the read's own R+P path
    assert plan["selection"] == rows and plan["entries"] == words and all(g is None for g in groups)
    direct = MP.pack_selection(text, dict(VOCAB), union, modality=True, clock=False, names=False)
    assert direct == rows == plan["selection"]
    # candidate v3's plan is unchanged: V's words on gate v1's targets, no modality mapping
    assert plan3["selection"] == expanded_selection(text, dict(VOCAB), **a) and plan3["entries"] == words_and_groups(plan3["selection"])[0]
    assert rc.selection_views(v4)["pack_options"] == res["pack_options"] and "pack_options" not in rc.selection_views(v3)
    assert rc.selector_name(v4) == "official+contractions+digits+gated+modality" and rc.selector_name(v3).endswith("gated")


def test_the_v4_plan_maps_no_clock_time_and_spells_no_name():
    """C and S are off: on a sentence each would change, candidate v4's plan is R+P's (modality only), not R+P+C's (TIME
    SEVEN) or R+P+S's (C-H-I-C-A-G-O), whichever form name the read's selection is given."""
    import scripts.meaning_pack_read as MPR
    from signtranslator.generation import meaning_pack as MP
    from signtranslator.generation.vocabulary_expansion import words_and_groups
    _, v4 = synthetic_bundles()
    union = dict(contractions=True, digits=True, fix_targets=frozenset(UNION), extra_vocab=None)
    pack = lambda text, **k: MP.pack_selection(text, dict(VOCAB), union, modality=True, **k)      # noqa: E731
    res = rc.selection_views(v4)
    for text, other, form in ((CLOCK, dict(clock=True), MPR.CLOCKED), (NAME, dict(names=True), MPR.SPELLED)):
        plan = rc.plan_text(v4, text)
        assert plan["selection"] == pack(text, clock=False, names=False)
        assert plan["selection"] != pack(text, **other) and MPR.selection(text, res, form)[0] == pack(text, **other)
    assert rc.plan_text(v4, CLOCK)["entries"] == ["bus", "leave", "seven"]
    assert words_and_groups(pack(CLOCK, clock=True))[0] == ["bus", "leave", "time", "seven"]
    assert rc.plan_text(v4, NAME)["entries"] == ["my", "brother", "live", "in"]
    assert words_and_groups(pack(NAME, names=True))[1][4:] == [0] * 7                  # C-H-I-C-A-G-O, had S been on


def test_what_p_changes_on_the_synthetic_vocabulary():
    v3, v4 = synthetic_bundles()
    got = {t: (rc.plan_text(v3, t)["entries"], rc.plan_text(v4, t)["entries"]) for t in SENTENCES}
    assert got["She can't come to the party tonight."] == (["she", "not", "come", "party", "tonight"],
                                                           ["she", "cannot", "come", "party", "tonight"])   # the CANNOT fallback
    assert got["We will have to wait for an hour."][1] == ["we", "will", "must", "wait", "for", "hour"]     # MUST: gate v2's
    for t in ("I don't have any money.", "It can't be true.", "I can't help laughing.", "Can't you see?"):
        assert got[t][0] == got[t][1], t                                       # never an epistemic or idiomatic "can't"
    assert "cannot" not in got["The sauce couldn't burn."][1]                  # an unsure "could": refused


def test_the_guard_traces_a_modal_p_signs_as_present():
    """Meaning guard v1 on the plan's rows: candidate v3's SHE NOT COME misses the ability modal (INCOMPLETE); candidate
    v4's SHE CANNOT COME carries it, so it is not missing."""
    from signtranslator.planning import meaning_trace as mt
    v3, v4 = synthetic_bundles()
    text = "She can't come to the party tonight."
    before = mt.meaning_trace(text, rc.plan_text(v3, text)["selection"], selector=rc.selector_name(v3), version="v1")
    after = mt.meaning_trace(text, rc.plan_text(v4, text)["selection"], selector=rc.selector_name(v4), version="v1")
    modal = lambda tr: [it for it in tr["items"] if it["type"] == "modality"]      # noqa: E731
    assert [it["state"] for it in modal(before)] == ["missing"] and before["guard"]["status"] == "incomplete"
    assert [it["state"] for it in modal(after)] == ["realized"] and after["guard"]["status"] == "complete"
    text = "We will have to wait for an hour."                    # MUST is a mapped sign: uncertain, not missing
    after = mt.meaning_trace(text, rc.plan_text(v4, text)["selection"], version="v1")
    assert all(it["state"] != "missing" for it in modal(after)) and any(it["state"] == "uncertain" for it in modal(after))


def test_a_spelled_word_is_refused(monkeypatch):
    import meaning_pack_read as MPR              # the module rc_translate imports (scripts/ on its path)
    _, v4 = synthetic_bundles()
    monkeypatch.setattr(MPR, "selection", lambda text, res, form: ([], ["s", "u"], [0, 0]))
    with pytest.raises(SystemExit, match="fingerspelling \\(S\\) is off"):
        rc.plan_text(v4, "Sue")


# ---- the switch, the fallback chain and the form on the synthetic world -----------------------------------------------

def base_timing(t):
    return dict(adopted=True, declared_rule_sha256=rc.TSTAR_RULE_SHA256, timing="tstar", verdict_key=rc.TSTAR_VERDICT_KEY,
                verdict_sha256=rc.TSTAR_VERDICT_SHA256, void=False, rule_declared="2026-12-25 15:18 UTC",
                verdict_stored="2026-12-25T22:29:40Z")


def mp_verdict(t, **change):
    """A fixture meaning pack verdict that switches the world's v4 on, with ``change`` applied (None deletes)."""
    v = dict(kind=rc.MP_VERDICT_KIND, declared_rule_sha256=rc.MP_RULE_SHA256, void=False, adopted=True, decision=["R+P", "R"],
             components=["modality"], base_timing=t["base_timing"], plan_sha256=t["mplan_sha"],
             outcome="R+P passes: P may join the base; a configuration that switches it on must cite this verdict",
             headline=dict(difference=dict(difference=SECRET)), primary=dict(likelihood_margin=SECRET))
    for k, x in change.items():
        if x is None:
            v.pop(k)
        else:
            v[k] = x
    return v


def mp_plan(t, **change):
    p = dict(kind="meaning-pack-read-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"],
             decision=["R+P", "R"], forms=["R", "R+P", "R+P+C", "R+P+S"], finger=[5.0, 4], rc0_sha256=rc.CANDIDATE_V2_CONFIG_SHA256,
             rc0_switch=[rc.TIMED_VERDICT_KEY, rc.TIMED_VERDICT_SHA256], candidate_sha256=rc.CANDIDATE_CONFIG_SHA256, nmm=False,
             meaning_guard=False, base_timing=t["base_timing"],
             gates=dict(v1=dict(key=GATE_KEY, sha256=t["gate_sha"]), v2=dict(key=G2_KEY, sha256=t["g2_sha"]),
                        union_fix_targets_sha256=t["union_sha"]),
             rule_constants=dict(components=["modality"], empty_density=1.2824, cap_ratio=1.75, floor_fraction=.365,
                                 single_fraction=1., core_margin=.1, max_letters=12,
                                 selection={"R": ["v1", []], "R+P": ["union", ["modality"]], "R+P+C": ["union", ["modality", "clock"]],
                                            "R+P+S": ["union", ["modality", "names"]]}))
    p.update(change)
    return p


@pytest.fixture
def t4(t3, monkeypatch):  # noqa: F811
    """t3's world (candidate v2 and v3 switched on by fixture verdicts) with t3's v3 as the pinned candidate v3, a fixture
    gate v2 extending the world's gate v1 (fix target "salt"), candidate v4 built from it plus the committed v4's P component,
    a fixture meaning pack read plan, and the aliases rc0 and rc0-candidate-v4 pointing at v4. ``install(payload)`` stores a
    meaning pack verdict and re-pins everything that names its hash."""
    monkeypatch.setattr(rc, "CANDIDATE_V3", t3["v3path"])
    monkeypatch.setattr(rc, "CANDIDATE_V3_NAME", t3["v3"]["name"])
    t = dict(t3)
    g2 = dict(kind="vocab-gate-v2", smoke=False, void=False, extends=dict(key=GATE_KEY, sha256=t3["gate_sha"]), admitted={},
              admitted_sha256=rc.canonical_sha256({}), spelling_allowed=False, fix_targets=["salt"],
              fix_targets_sha256=rc.canonical_sha256(["salt"]), targets=dict(salt=dict(passes=True, v3d_r5=SECRET)))
    t["g2_sha"] = put(t3["store"], G2_KEY, g2)
    t["union_sha"] = rc.canonical_sha256(["cut", "onion", "salt"])
    t["base_timing"] = base_timing(t)
    t["mplan_sha"] = put(t3["store"], MPLAN_KEY, mp_plan(t))
    for name, x in (("MP_VERDICT_KEY", MP_KEY), ("MP_PLAN_KEY", MPLAN_KEY), ("MP_PLAN_SHA256", t["mplan_sha"]),
                    ("MP_GATE_V2_KEY", G2_KEY), ("MP_GATE_V2_SHA256", t["g2_sha"]), ("MP_UNION_SHA256", t["union_sha"])):
        monkeypatch.setattr(rc, name, x)
    v4 = copy.deepcopy(t3["v3"])
    v4.update(name="rc0-candidate-v4-test", meaning_pack=copy.deepcopy(committed()["meaning_pack"]))
    v4["meaning_pack"].update(base_candidate=dict(name=t3["v3"]["name"], sha256=rc.CANDIDATE_V3_CONFIG_SHA256),
                              read_plan=dict(key=MPLAN_KEY, sha256=t["mplan_sha"]),
                              fix_targets=dict(gate_v2=dict(key=G2_KEY, sha256=t["g2_sha"], kind="vocab-gate-v2"),
                                               union_sha256=t["union_sha"]))
    path = t3["tmp"] / "candidate_v4.json"
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, **{"rc0-candidate-v4": path, "rc0": path,
                                                                        "rc0-candidate-v3": t3["v3path"]}))

    def install(payload, config=None):
        sha = put(t3["store"], MP_KEY, payload)
        c = copy.deepcopy(config or v4)
        c["meaning_pack"]["verdict"].update(key=MP_KEY, sha256=sha)
        monkeypatch.setattr(rc, "MP_VERDICT_SHA256", sha)
        monkeypatch.setattr(rc, "CANDIDATE_V4_CONFIG_SHA256", rc.canonical_sha256(c))
        write(t3["tmp"], c, "candidate_v4.json")
        t["v4"] = c
        return c
    t.update(v4path=path, install=install, g2=g2)
    install(mp_verdict(t))
    return t


def spec(t):
    return f"dir:{t['tmp'] / 'store'}"


def run(t, text, name, *config):
    out = t["tmp"] / name / "s.state.npz"
    rc.main(["translate", text, "--no-render", "--state-out", str(out), *config, *t["ccommon"]])
    return out, json.loads(out.with_suffix(".json").read_text())


SID = "round15-eval-core_crossfade@predicted:0"


def golden(t, rec, text, form):
    """The meaning pack read's own composition (its timing_record at T* and compose_forms, F from its plan) of ``form`` from
    the same bundle and clips."""
    import scripts.meaning_pack_read as MPR
    config, _ = rc.load_config(t["v4path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    b, res = rc.read_views(bundle)
    timing = MPR.timing_record(text, res, b, "tstar")
    assert MPR.check_timing(timing) == []
    words = sorted({w for f in MPR.FORMS for w in timing["forms"][f]["words"]} | set(timing["official"]["words"]))
    states, _ = rc.resolve_words(words, bundle, config, rc.open_store(spec(t), t["tmp"] / "work"), t["tmp"] / "work",
                                 missing="generate", device="cpu")
    forms, recs = MPR.compose_forms(b, res, states, [dict(timing, text=text, stratum="changed")],
                                    dict(base_options=["--core-margin", "0.1"], finger=[5.0, 4]), template=None)
    return timing, forms[form][0], recs[form][0]


def same_state(a, b):
    return (np.array_equal(np.asarray(a.timestamps), np.asarray(b.timestamps)) and set(a.channels) == set(b.channels)
            and all(np.array_equal(a.channels[k].values, c.values) and np.array_equal(a.channels[k].valid, c.valid)
                    for k, c in b.channels.items()))


def test_switched_on_rc0_runs_v4_the_reads_r_plus_p_bit_for_bit(t4, capsys):
    import scripts.stacked_read as S
    assert SID == f"round15-eval-{S.VARIANT}@predicted:0"
    out, rec = run(t4, TEXT, "v4", "--sample-id", SID)                      # no --config: rc0, the three switches on
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err + json.dumps(rec)
    assert rec["form"] == "rc0-candidate-v4-test" and printed.out.splitlines()[-1].endswith("\tform: rc0-candidate-v4-test")
    s = rec["config"]["switch"]
    assert rec["config"]["requested"] == "rc0" and s["on"] is True and "fallback" not in rec["config"]
    assert s["tstar"]["on"] is True and s["tstar"]["timed"]["on"] is True
    assert s["sha256"] == hashlib.sha256(t4["store"].get(MP_KEY)).hexdigest()
    w = rec["warnings"][0]
    assert "switched on by the meaning pack read, timing floor and cap read and timed vocabulary read verdicts" in w
    assert w.index(MP_KEY) < w.index(TSTAR_KEY) < w.index(TIMED_KEY)
    mp = rec["meaning_pack"]
    assert rec["selection"]["entries"] == ["cut", "onion", "half"] == mp["words"] == mp["base_words"] and not mp["changed"]
    assert mp["frames"] == rec["plan"]["frames"] == rec["state"]["frames"] == mp["base_frames"] and mp["mapped_rows"] == []
    assert mp["checked_against"] == "meaning_pack_read.compose_at" and mp["base_timing"] == "tstar"
    assert mp["plan_cores"] == rec["plan"]["cores"] and all(c >= n for c, n in zip(mp["plan_cores"], mp["floor_needs"]))
    assert rec["finger_filter"]["hz"] == 5.0 and rec["meaning_guard"]["version"] == "meaning-trace-v1" and "nmm" not in rec
    assert not {"timing_floor_cap", "timed_vocabulary"} & set(rec)
    timing, gold, grec = golden(t4, rec, TEXT, "R+P")
    assert timing["forms"]["R+P"]["frames"] == mp["frames"] and same_state(load(out, rec), gold) and grec["cores"] == rec["plan"]["cores"]
    # where P maps nothing, v4 is v3: the same words, frames and motion (only the record's labels differ)
    out3, rec3 = run(t4, TEXT, "v3", "--config", "rc0-candidate-v3", "--sample-id", SID)
    assert rec3["form"] == t4["v3"]["name"] and rec3["state"]["sha256"] == rec["state"]["sha256"]
    assert rec3["timing_floor_cap"]["frames"] == mp["frames"] and "meaning_pack" not in rec3


def test_when_p_changes_the_words_the_state_is_the_reads_r_plus_p(t4, monkeypatch):
    """The world's vocabulary holds no modal sign, so P's mapping is stood in for (``meaning_pack.map_inability``, which
    ``pack_selection`` calls when ``modality`` is on, adds a mapped HEAT after CUT): the plan, the frames (V_t at T*) and
    the state follow the read's R+P path, bit for bit."""
    from signtranslator.generation import meaning_pack as MP

    def mapped(rows, text, vocab, **k):
        out = []
        for r in rows:
            out.append(r)
            if r.get("entry") == "cut":
                out.append(dict(tokens=[], entry="heat", kind="exact", via="modality", rule="future", mapped=True, modal="will",
                                concept="future", source="cut", note="a stand-in"))
        return out
    monkeypatch.setattr(MP, "map_inability", mapped)
    out, rec = run(t4, TEXT, "changed", "--sample-id", SID)
    mp = rec["meaning_pack"]
    assert rec["selection"]["entries"] == ["cut", "heat", "onion", "half"] == mp["words"] and mp["changed"]
    assert mp["base_words"] == ["cut", "onion", "half"] and mp["frames"] > mp["base_frames"] >= mp["official_frames"]
    assert mp["mapped_rows"] == [dict(tokens=[], entry="heat", via="modality", rule="future", mapped=True, modal="will", concept="future")]
    timing, gold, grec = golden(t4, rec, TEXT, "R+P")
    assert timing["forms"]["R+P"]["frames"] == mp["frames"] == rec["state"]["frames"]
    assert same_state(load(out, rec), gold) and grec["cores"] == rec["plan"]["cores"]
    _, rec3 = run(t4, TEXT, "v3-beside", "--config", "rc0-candidate-v3", "--sample-id", SID)
    assert rec3["selection"]["entries"] == mp["base_words"] and rec3["state"]["frames"] == mp["base_frames"]


def test_without_the_meaning_pack_verdict_rc0_falls_back_to_v3_visibly(t4, capsys):
    (t4["tmp"] / "store" / MP_KEY).unlink()
    out, rec = run(t4, TEXT, "fallback-v3", "--sample-id", SID)                               # rc0
    printed = capsys.readouterr()
    reason = "no meaning pack verdict is stored"
    v3name = t4["v3"]["name"]
    assert rec["form"] == f"{v3name} (FALLBACK: {reason})"
    assert printed.out.splitlines()[-1] == f"{out}\tmeaning: {rec['meaning_guard']['summary']}\tform: {v3name} (FALLBACK: {reason})"
    assert f"rc0 (rc0-candidate-v4-test) is not switched on: {reason}" in printed.err
    assert "Falling back to RC0 candidate v3" in printed.err and "the meaning pack P" in printed.err
    fb = rec["config"]["fallback"]
    assert fb["to"] == v3name and fb["path"] == str(t4["v3path"]) and fb["switch"]["on"] is False
    assert fb["switch"]["tstar"]["on"] is True and rec["config"]["path"] == str(t4["v3path"])
    assert rec["config"]["name"] == v3name and rec["config"]["switch"]["on"] is True and "meaning_pack" not in rec
    assert rec["timing_floor_cap"]["checked_against"] == "timing_floor_cap_read.compose_at"
    assert rec["warnings"][0].startswith("fallback: ") and "timing floor and cap read and timed vocabulary read" in rec["warnings"][1]
    _, rec3 = run(t4, TEXT, "v3", "--config", "rc0-candidate-v3", "--sample-id", SID)
    assert rec["state"]["sha256"] == rec3["state"]["sha256"]
    with pytest.raises(SystemExit, match="--require-switch: .* is not switched on: no meaning pack verdict"):
        run(t4, TEXT, "req", "--require-switch")
    with pytest.raises(SystemExit, match="the meaning pack read's, the timing floor and cap read's and the timed vocabulary"):
        run(t4, TEXT, "by-path", "--config", str(t4["v4path"]))
    _, rec = run(t4, TEXT, "allowed", "--config", str(t4["v4path"]), "--allow-candidate")
    assert rec["config"]["name"] == "rc0-candidate-v4-test" and "not adopted by a declared read" in rec["warnings"][0]
    assert "verdicts do not switch it on" in rec["warnings"][0] and "fallback" not in rec["config"]


def test_without_the_tstar_verdict_too_rc0_falls_back_to_v2_then_official(t4, capsys):
    (t4["tmp"] / "store" / MP_KEY).unlink()
    (t4["tmp"] / "store" / TSTAR_KEY).unlink()
    _, rec = run(t4, TEXT, "fallback-v2", "--sample-id", SID)
    err = capsys.readouterr().err
    reason = "candidate v3's switch is off: no timing floor and cap verdict is stored"
    v2name = t4["v2"]["name"]
    assert rec["form"] == f"{v2name} (FALLBACK: {reason})" and rec["config"]["fallback"]["to"] == v2name
    assert "Falling back to RC0 candidate v2" in err and "the meaning pack and the timing floor and cap are off" in err
    assert rec["timed_vocabulary"]["checked_against"] == "timed_vocab_read.compose_at" and "timing_floor_cap" not in rec
    (t4["tmp"] / "store" / TIMED_KEY).unlink()
    _, rec = run(t4, TEXT, "fallback-official", "--sample-id", SID)
    err = capsys.readouterr().err
    assert rec["form"].startswith("official (FALLBACK: candidate v3's switch is off: the timed vocabulary switch")
    assert "the timing floor and cap and the meaning pack are off" in err
    fb = rec["config"]["fallback"]
    assert fb["to"] == "official" and rec["config"]["status"] == "official" and "switch" not in rec["config"]
    assert not {"finger_filter", "timed_vocabulary", "timing_floor_cap", "meaning_pack"} & set(rec)
    assert rec["meaning_guard"]["version"] == "meaning-trace-v1"
    with pytest.raises(SystemExit, match="--require-switch"):
        run(t4, TEXT, "req", "--config", "rc0-candidate-v4", "--require-switch")


def test_every_way_the_meaning_pack_verdict_or_plan_can_fail_switches_it_off(t4, monkeypatch):
    other = dict(t4["base_timing"], verdict_sha256="0" * 64)
    cases = [(dict(void=True), "void"), (dict(void=None), "void"), (dict(adopted=False), "did not adopt"),
             (dict(adopted=None), "did not adopt"), (dict(adopted=1), "did not adopt"),
             (dict(decision=["R+P+S", "R"]), "decision"), (dict(decision=None), "decision"),
             (dict(components=["modality", "clock"]), "components"), (dict(components=None), "components"),
             (dict(outcome="R+P fails: the base stays without P"), "outcome"), (dict(outcome=None), "outcome"),
             (dict(base_timing=dict(t4["base_timing"], timing="vt")), "not read at T*"), (dict(base_timing=other), "not read at T*"),
             (dict(base_timing=dict(t4["base_timing"], void=True)), "not read at T*"), (dict(base_timing=None), "not read at T*"),
             (dict(kind="timing-floor-cap-read-verdict"), "not the declared"), (dict(declared_rule_sha256="0" * 64), "not the declared"),
             (dict(plan_sha256="0" * 64), "another plan"), (dict(plan_sha256=None), "another plan")]
    for k, (change, reason) in enumerate(cases):
        c = t4["install"](mp_verdict(t4, **change))
        s = rc.mpack_switch(rc.open_store(spec(t4), t4["tmp"] / f"w{k}"), c, spec(t4))
        assert s["on"] is False and reason in s["reason"] and s["tstar"]["on"] is True, (change, s)
        assert SECRET not in json.dumps(s)
    # the read's plan: each field the form depends on, moved, switches it off (the plan pinned in its place)
    rule = mp_plan(t4)["rule_constants"]
    for k, change in enumerate((dict(finger=[1.9, 1]), dict(nmm=True), dict(smoke=True), dict(base="v1"),
                                dict(rc0_sha256="0" * 64), dict(rc0_switch=[rc.TIMED_VERDICT_KEY, "0" * 64]),
                                dict(candidate_sha256="0" * 64), dict(base_options=["--core-margin", "0.2"]), dict(base_options=[]),
                                dict(decision=["R", "R+P"]), dict(kind="timing-floor-cap-read-plan"),
                                dict(base_timing=dict(t4["base_timing"], timing="vt")),
                                dict(gates=dict(mp_plan(t4)["gates"], union_fix_targets_sha256="0" * 64)),
                                dict(gates=dict(mp_plan(t4)["gates"], v2=dict(key=G2_KEY, sha256="0" * 64))),
                                dict(gates=dict(mp_plan(t4)["gates"], v1=dict(key=GATE_KEY, sha256="0" * 64))),
                                *(dict(rule_constants=dict(rule, **{f: x})) for f, x in
                                  (("components", ["modality", "clock"]), ("cap_ratio", 2.), ("floor_fraction", .5),
                                   ("single_fraction", .365), ("core_margin", .2), ("empty_density", 1.3),
                                   ("selection", dict(rule["selection"], **{"R+P": ["v1", ["modality"]]})),
                                   ("selection", dict(rule["selection"], **{"R+P": ["union", ["modality", "clock"]]})))))):
        sha = put(t4["store"], MPLAN_KEY, mp_plan(t4, **change))
        monkeypatch.setattr(rc, "MP_PLAN_SHA256", sha)
        v4 = copy.deepcopy(t4["v4"])
        v4["meaning_pack"]["read_plan"]["sha256"] = sha
        c = t4["install"](mp_verdict(dict(t4, mplan_sha=sha)), v4)
        s = rc.mpack_switch(rc.open_store(spec(t4), t4["tmp"] / f"p{k}"), c, spec(t4))
        assert s["on"] is False and "is not this configuration's" in s["reason"], (change, s)
    # a plan whose bytes are not the pinned plan
    put(t4["store"], MPLAN_KEY, mp_plan(t4, note="edited"))
    s = rc.mpack_switch(rc.open_store(spec(t4), t4["tmp"] / "pe"), c, spec(t4))
    assert s["on"] is False and "stored plan is not the one pinned" in s["reason"]


def test_mpack_pin_mutations_switch_it_off(t4, monkeypatch):
    store = rc.open_store(spec(t4), t4["tmp"] / "wp")
    assert rc.mpack_switch(store, t4["v4"], spec(t4))["on"] is True
    # the verdict's SHA-256 pin in code: any other object is refused before a field is read
    with monkeypatch.context() as m:
        m.setattr(rc, "MP_VERDICT_SHA256", "0" * 64)
        assert "pinned in code" in rc.mpack_switch(store, t4["v4"], spec(t4))["reason"]
    put(t4["store"], MP_KEY, mp_verdict(t4, note="another object"))
    assert "MP_VERDICT_SHA256" in rc.mpack_switch(store, t4["v4"], spec(t4))["reason"]
    t4["install"](mp_verdict(t4))
    # the configuration pin: an edited file is never switched on and is refused by its alias
    c = copy.deepcopy(t4["v4"])
    c["description"] += " (edited)"
    assert "CANDIDATE_V4_CONFIG_SHA256" in rc.mpack_switch(store, c, spec(t4))["reason"]
    path = write(t4["tmp"], c, "edited_v4.json")
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, rc0=path))
    with pytest.raises(SystemExit, match=r"not the pinned candidate configuration \(CANDIDATE_V4_CONFIG_SHA256\)"):
        rc.load_switched("rc0", allow_candidate=False, store_factory=lambda: store, store_spec=spec(t4))
    # the verdict key, kind and rule pinned in code
    for name in ("MP_VERDICT_KEY", "MP_VERDICT_KIND", "MP_RULE_SHA256"):
        with monkeypatch.context() as m:
            m.setattr(rc, name, "x")
            assert "pinned in code" in rc.mpack_switch(store, t4["v4"], spec(t4))["reason"]
    # candidate v3 moved under it: its pin fails, so v3's switch (and v4) is off
    with monkeypatch.context() as m:
        m.setattr(rc, "CANDIDATE_V3_CONFIG_SHA256", "0" * 64)
        s = rc.mpack_switch(store, t4["v4"], spec(t4))
        assert s["on"] is False and "candidate v3" in s["reason"]
    # R2 only; a cached copy is never read; a void marker switches it off
    with monkeypatch.context() as m:
        m.setattr(rc, "SWITCH_STORES", ("r2",))
        assert "only from ['r2']" in rc.mpack_switch(store, t4["v4"], spec(t4))["reason"]
    store.get(MP_KEY)                                      # a cached copy now exists; the store's object changes under it
    t4["install"](mp_verdict(t4, void=True))
    assert "void" in rc.mpack_switch(store, t4["v4"], spec(t4))["reason"]
    t4["install"](mp_verdict(t4))
    t4["store"].put(MP_KEY.rsplit("/", 1)[0] + "/void/draw201.json", b"{}")
    assert "void marker" in rc.mpack_switch(store, t4["v4"], spec(t4))["reason"]


def test_gate_v2_and_the_union_are_checked_when_the_bundle_is_built(t4):
    config, _ = rc.load_config(t4["v4path"], allow_candidate=True)
    rstore = rc.open_store(spec(t4), t4["tmp"] / "wg")
    expansion = dict(fix_targets=["cut", "onion"])
    got = rc.mpack_union(rstore, config, expansion)
    assert got["fix_targets"] == ["cut", "onion", "salt"] and got["fix_targets_sha256"] == t4["union_sha"]
    assert got["gate_v2_fix_targets"] == ["salt"] and SECRET not in json.dumps(got)
    for k, change in enumerate((dict(void=True), dict(smoke=True), dict(kind="vocab-gate"), dict(admitted={"x": 1.}),
                                dict(spelling_allowed=True), dict(extends=dict(key=GATE_KEY, sha256="0" * 64)),
                                dict(fix_targets_sha256="0" * 64), dict(fix_targets=["salt", "knife"]))):
        g = dict(t4["g2"], **change)
        key = f"v{k}/vocab-gate-v2/gate.json"
        c = copy.deepcopy(config)
        c["meaning_pack"]["fix_targets"]["gate_v2"].update(key=key, sha256=put(t4["store"], key, g))
        with pytest.raises(SystemExit):
            rc.mpack_union(rstore, c, expansion)
    with pytest.raises(SystemExit, match="not the meaning pack read's"):           # another gate v1: another union
        rc.mpack_union(rstore, config, dict(fix_targets=["cut"]))
    t4["store"].put("v/vocab-gate-v2/void/marker.json", b"{}")
    with pytest.raises(SystemExit, match="void marker"):
        rc.mpack_union(rstore, config, expansion)


def test_the_r_plus_p_composition_is_refused_when_it_differs_from_the_reads(t4, monkeypatch):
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
    with pytest.raises(SystemExit, match="differs from the meaning pack read's"):
        run(t4, TEXT, "refused")
    assert not (t4["tmp"] / "refused" / "s.state.npz").exists()
    monkeypatch.setattr(MPR, "compose_at", lambda *a, **k: (lambda s, fp: (s, dict(fp, cores=[c + 1 for c in fp["cores"]])))(*real(*a, **k)))
    with pytest.raises(SystemExit, match="cores are not the read's"):
        run(t4, TEXT, "refused-cores")


def test_mpack_form_refuses_what_the_reads_checks_reject(t4, monkeypatch):
    import meaning_pack_read as MPR
    import timing_floor_cap_read as TFC
    monkeypatch.setattr(MPR, "check_timing", lambda rec: ["R+P: a core below its floor"])
    with pytest.raises(SystemExit, match="timing check fails on this sentence: R\\+P: a core below its floor"):
        run(t4, TEXT, "bad-timing")
    monkeypatch.setattr(MPR, "check_timing", lambda rec: [])
    real = TFC.timing_record
    monkeypatch.setattr(TFC, "timing_record", lambda *a: dict(real(*a), frames=dict(real(*a)["frames"], **{TFC.ARM: 1})))
    with pytest.raises(SystemExit, match="is not candidate v3's form"):
        run(t4, TEXT, "bad-base")
    monkeypatch.setattr(TFC, "timing_record", real)
    _, rec = run(t4, TEXT, "ok")
    config, _ = rc.load_config(t4["v4path"], allow_candidate=True)
    bundle = rc.load_bundle(Path(rec["bundle"]["path"]), config)
    assert rc.mpack_form(bundle, config, TEXT, rc.plan_text(bundle, TEXT))["words"] == rec["selection"]["entries"]
    with pytest.raises(SystemExit, match="are not the plan's"):
        rc.mpack_form(bundle, config, TEXT, dict(entries=["onion"], selection=[]))
    with pytest.raises(SystemExit, match="needs candidate v4's bundle"):
        rc.mpack_form(dict(bundle, meaning_pack=None), config, TEXT, dict(entries=[]))


def test_v1_v2_and_v3_are_unchanged_beside_v4(t4, capsys):
    _, rec = run(t4, TEXT, "v1", "--config", "rc0-candidate")
    assert "rc0-candidate (rc0-candidate-test) is not switched on: no stacked verdict is stored yet" in capsys.readouterr().err
    assert rec["config"]["status"] == "official" and rec["form"].startswith("official (FALLBACK: ")
    _, rec = run(t4, TEXT, "v2", "--config", "rc0-candidate-v2", "--require-switch")
    assert rec["form"] == t4["v2"]["name"] and not {"timing_floor_cap", "meaning_pack"} & set(rec)
    assert rec["timed_vocabulary"]["checked_against"] == "timed_vocab_read.compose_at"
    _, rec = run(t4, TEXT, "v3", "--config", "rc0-candidate-v3", "--require-switch")
    assert rec["form"] == t4["v3"]["name"] and "meaning_pack" not in rec and "tstar" not in rec["config"]["switch"]
    assert rec["timing_floor_cap"]["checked_against"] == "timing_floor_cap_read.compose_at"
    assert rec["meaning_guard"]["trace_file"] and "switched on by the timing floor and cap read and timed vocabulary read" in rec["warnings"][0]


def test_switch_chain_lists_the_verdicts_outermost_first():
    timed = dict(key="t", sha256="1")
    tstar = dict(key="s", sha256="2", timed=timed)
    assert rc.switch_chain(dict(key="m", sha256="3", tstar=tstar)) == [dict(key="m", sha256="3", tstar=tstar), tstar, timed]
    assert rc.switch_chain(tstar) == [tstar, timed] and rc.switch_chain(timed) == [timed]


def test_the_reproduction_check_pins_its_stored_objects_and_passed():
    import scripts.rc0_candidate_v4_check as C
    report = json.loads((ROOT / "reports" / "rc0_candidate_v4_reproduction.json").read_text())
    for pin, stored in ((C.SMOKE_ENTRIES, report["smoke_entries"]), (C.SMOKE_DRAW, report["smoke_draw"]),
                        (C.ENTRIES, report["stored_sentences"]["entries"])):
        assert isinstance(pin, tuple) and rc._sha(pin[1]) and dict(key=pin[0], sha256=pin[1]) == stored
    assert all(k.startswith(C.PREFIX + "/") for k in (C.ENTRIES[0], C.SMOKE_ENTRIES[0], C.SMOKE_DRAW[0]))
    assert report["passed"] is True and report["config"]["sha256"] == rc.CANDIDATE_V4_CONFIG_SHA256
    assert report["switch"]["on"] is True and report["switch"]["sha256"] == rc.MP_VERDICT_SHA256
    s = report["stored_sentences"]
    assert s["sentences"] == s["identical"] == 1803 and not s["differ"] and not s["refused"] and s["p_changed"] == 900
    assert {k: v["p_changed"] for k, v in s["per_stratum"].items()} == dict(natural=68, changed=831, names=0, clock=1)
    assert len(report["smoke_sentences"]) == 7 and all(x["identical"] for r in report["smoke_sentences"] for x in r["compose"].values())
    demo = {d["id"]: d for d in report["demo_sentences"]}
    assert demo["v1-03"]["v4"]["words"] == ["she", "cannot", "come", "party", "tonight"]
    assert (demo["v1-03"]["guard_v1"]["before"]["status"], demo["v1-03"]["guard_v1"]["after"]["status"]) == ("incomplete", "complete")


# ---- the mapping code pin and the golden ------------------------------------------------------------------------------

#: the files an independent review found the plan path loads (a hand-listed pin missed them): the closure must hold them
REVIEW_FILES = ("scripts/round15_compose_eval.py", "scripts/modality_read.py", "scripts/round15_stage2.py",
                "signtranslator/generation/compositional_grammar.py", "signtranslator/generation/composition_v2.py",
                "scripts/timed_vocab_read.py", "scripts/timing_floor_cap_read.py", "signtranslator/planning/proper_nouns.py",
                "signtranslator/grammar/nmm_layer.py", "signtranslator/generation/meaning_pack.py",
                "signtranslator/generation/vocabulary_expansion.py", "signtranslator/planning/meaning_trace.py",
                "scripts/meaning_pack_read.py", "signtranslator/generation/timed_vocabulary.py",
                "signtranslator/generation/timing_floor_cap.py", "signtranslator/generation/compositional.py")


def code_copy(root: Path) -> Path:
    """A copy of every pinned file under ``root``."""
    for rel in rc.mpack_code_pins():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes((ROOT / rel).read_bytes())
    return root


def drop_so_opener(root: Path) -> None:
    """The review's demonstration: "so" no longer an NMM-layer opener changes "So may I come in?" from COME IN to
    MAYBE COME IN."""
    f = root / "signtranslator/grammar/nmm_layer.py"
    text = f.read_text()
    assert 'OPENERS = frozenset({"so", ' in text
    f.write_text(text.replace('OPENERS = frozenset({"so", ', 'OPENERS = frozenset({', 1))


def test_the_plan_paths_code_is_the_code_the_read_ran(tmp_path):
    pins = rc.mpack_code_pins()
    assert rc.mpack_code_misses() == [] and rc.MP_CODE_COMMIT == "9db0ac7" and len(pins) == 177
    assert hashlib.sha256(rc.MP_CODE_PINS.read_bytes()).hexdigest() == rc.MP_CODE_PINS_SHA256
    assert set(REVIEW_FILES) <= set(pins) and all(rc._sha(x) for x in pins.values()) and "scripts/rc_translate.py" not in pins
    # a copy is clean; an edited opener list, a broken mapping or a missing file is a miss (bytes only: nothing imported)
    root = code_copy(tmp_path / "code")
    assert rc.mpack_code_misses(root) == []
    drop_so_opener(root)
    assert rc.mpack_code_misses(root) == ["signtranslator/grammar/nmm_layer.py"]
    (root / "signtranslator/generation/meaning_pack.py").write_text("def broken(:\n")
    (root / "scripts/meaning_pack_read.py").unlink()
    assert sorted(rc.mpack_code_misses(root)) == ["scripts/meaning_pack_read.py", "signtranslator/generation/meaning_pack.py",
                                                 "signtranslator/grammar/nmm_layer.py"]


def test_the_pins_file_is_itself_pinned(tmp_path, monkeypatch):
    edited = tmp_path / "pins.json"
    edited.write_bytes(rc.MP_CODE_PINS.read_bytes().replace(b'"commit": "9db0ac7"', b'"commit": "9db0ac8"'))
    monkeypatch.setattr(rc, "MP_CODE_PINS", edited)
    with pytest.raises(ValueError, match="MP_CODE_PINS_SHA256"):
        rc.mpack_code_pins()
    assert rc.mpack_code_misses() == ["pins.json (not the code pins pinned in code (MP_CODE_PINS_SHA256))"]
    monkeypatch.setattr(rc, "MP_CODE_PINS", tmp_path / "absent.json")
    assert rc.mpack_code_misses()[0].startswith("absent.json (")


def git_show(rel: str) -> bytes | None:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "show", f"{rc.MP_CODE_COMMIT}:{rel}"], capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def test_every_pinned_hash_is_the_files_hash_at_the_reads_commit():
    """Recomputed from ``git show 9db0ac7:<file>``: a re-pin (with a hand-edited verification) cannot pass."""
    import shutil
    import subprocess
    if shutil.which("git") is None or subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", f"{rc.MP_CODE_COMMIT}^{{commit}}"],
                                                     capture_output=True).returncode != 0:
        pytest.skip(f"git or commit {rc.MP_CODE_COMMIT} not available here")
    pins = rc.mpack_code_pins()
    wrong = [rel for rel, sha in pins.items() if (lambda b: b is None or hashlib.sha256(b).hexdigest() != sha)(git_show(rel))]
    assert wrong == []


def test_the_pinned_files_are_the_plan_paths_import_closure(t4):
    """The closure computed now (a fresh process running candidate v4's plan path on ``MP_CLOSURE_TEXTS`` with the world's
    candidate v4 bundle) is exactly the pinned set: a new import cannot escape the pin."""
    _, rec = run(t4, TEXT, "closure", "--sample-id", SID)
    got = rc.mpack_code_closure(Path(rec["bundle"]["path"]), t4["v4path"])
    assert set(got) == set(rc.mpack_code_pins()), (sorted(set(got) - set(rc.mpack_code_pins())), sorted(set(rc.mpack_code_pins()) - set(got)))


def test_an_edited_nmm_opener_switches_v4_off_and_rc0_falls_back_to_v3_visibly(t4, tmp_path, monkeypatch, capsys):
    root = code_copy(tmp_path / "code")
    drop_so_opener(root)
    monkeypatch.setattr(rc, "MP_CODE_ROOT", root)
    s = rc.mpack_switch(rc.open_store(spec(t4), t4["tmp"] / "wc"), t4["v4"], spec(t4))
    assert s["on"] is False and s["tstar"]["on"] is True and "the mapping code is not the code the meaning pack read ran" in s["reason"]
    assert "nmm_layer.py" in s["reason"] and s["sha256"] is None               # refused before the verdict is read
    _, rec = run(t4, TEXT, "edited-opener", "--sample-id", SID)
    assert rec["form"].startswith(f"{t4['v3']['name']} (FALLBACK: the mapping code is not the code the meaning pack read ran")
    assert rec["config"]["fallback"]["to"] == t4["v3"]["name"] and "meaning_pack" not in rec
    assert "Falling back to RC0 candidate v3" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--require-switch: .* the mapping code"):
        run(t4, TEXT, "edited-opener-req", "--require-switch")


def test_a_broken_meaning_pack_falls_back_to_v3_instead_of_crashing(t4, tmp_path, monkeypatch, capsys):
    """A SyntaxError in meaning_pack.py: the bytes differ, so candidate v4 is off before anything of P's code is imported;
    rc0 runs candidate v3, which imports none of it (any import of it here raises)."""
    import sys
    root = code_copy(tmp_path / "code")
    (root / "signtranslator/generation/meaning_pack.py").write_text("def broken(:\n")
    monkeypatch.setattr(rc, "MP_CODE_ROOT", root)
    for name in ("signtranslator.generation.meaning_pack", "meaning_pack_read", "scripts.meaning_pack_read"):
        monkeypatch.setitem(sys.modules, name, None)                              # importing it raises ImportError
    _, rec = run(t4, TEXT, "broken-pack", "--sample-id", SID)
    assert rec["form"].startswith(f"{t4['v3']['name']} (FALLBACK: the mapping code is not") and "meaning_pack.py" in rec["form"]
    assert rec["timing_floor_cap"]["checked_against"] == "timing_floor_cap_read.compose_at"
    assert "Falling back to RC0 candidate v3" in capsys.readouterr().err


GOLDEN = ROOT / "reports" / "rc0_candidate_v4_golden.json"


def test_the_golden_holds_ids_and_hashes_of_every_stored_sentence():
    import scripts.rc0_candidate_v4_check as C
    g = json.loads(GOLDEN.read_text())
    assert g["kind"] == C.GOLDEN_KIND and g["form"] == "R+P" and g["timing"] == "tstar"
    assert g["entries"] == dict(key=C.ENTRIES[0], sha256=C.ENTRIES[1]) and g["sentences"] == len(g["rows"]) == 1803
    assert g["rows_sha256"] == hashlib.sha256(json.dumps(g["rows"]).encode()).hexdigest()
    assert len({i for i, _ in g["rows"]}) == 1803 and all(rc._sha(h) and isinstance(i, str) for i, h in g["rows"])
    assert set(g) == {"kind", "form", "timing", "entries", "sentences", "rows_sha256", "rows", "note"}     # no text field
    # golden_hash is a pure function of the plan's fields
    assert C.golden_hash(["a"], [None], 3, 2, 1) == C.golden_hash(("a",), (None,), 3.0, 2, 1) != C.golden_hash(["a"], [None], 4, 2, 1)


def test_v4s_plan_path_reproduced_the_golden_of_every_stored_sentence_on_the_pinned_code():
    """``rc0_candidate_v4_check.py golden-verify`` re-planned the read's 1,803 stored sentences through candidate v4's plan
    path (R2 needed; this suite runs without R2 credentials, tests/conftest.py) and found the words and frames the read
    measured for R+P on every one, running exactly the code pinned now (``MP_CODE_PINS``). Re-pinning edited mapping code
    without a new verification fails here; an edit without re-pinning switches v4 off at run time."""
    g = json.loads(GOLDEN.read_text())
    v = json.loads((ROOT / "reports" / "rc0_candidate_v4_golden_verify.json").read_text())
    assert v["passed"] is True and v["same_ids"] is True and v["differ"] == [] and v["sentences"] == v["identical"] == 1803
    assert v["golden_sha256"] == hashlib.sha256(GOLDEN.read_bytes()).hexdigest() and v["golden_rows_sha256"] == g["rows_sha256"]
    assert v["recomputed_rows_sha256"] == g["rows_sha256"]
    assert v["code_sha256"] == rc.mpack_code_pins() and v["code_pinned"] is True and v["code_pins_sha256"] == rc.MP_CODE_PINS_SHA256
