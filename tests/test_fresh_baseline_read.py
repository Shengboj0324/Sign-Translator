"""The fresh baseline read (scripts/fresh_baseline_read.py, runpod/fleet/fresh_baseline.sh, reports/fresh_baseline_rule.md, a draft until
declared): report only. The pins against rc_translate's, the rebinding and its restoration, the store's hygiene (no mirror, no dev set, only
the two sets' own states), the forms (the official form at the official frames, unfiltered, never a copy), the text-aware maps, the
reference and its control, the report (levels, paired differences, gap shares, the wrist guard as report, void), the power model, the SRT
check, every job step end to end on a local store, the rule, the job and mutants. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import fresh_baseline_read as FB  # noqa: E402
import dm70_fresh_set as F  # noqa: E402
import lexical_miss_confirm_read as LC  # noqa: E402
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import timed_vocab_read as TV  # noqa: E402
import test_lexical_miss_read as TX  # noqa: E402

small_concept_map = TX.small_concept_map                       # the same small concept map as the lexical-miss tests (autouse fixture)
SOURCE = (ROOT / "scripts/fresh_baseline_read.py").read_text()
JOB = ROOT / FB.JOB_FILE
RES, BUNDLE = TX.RES, TX.BUNDLE
NAT_TEXTS = ["She said we will go home.", "The conference was big.", "Children eat rice.", "We go home.",
             "She said the community will cook rice.", "We eat rice.", "She said the dog will go home.", "The big dog eats rice.",
             "We will cook rice.", "The dog will eat rice."]
FL_TEXTS = ["We eat rice.", "We eat rice.", "The big dog eats rice.", "She said we will go home.", "She said we will go home.", "Children eat rice."]


# ---- pins ----------------------------------------------------------------------------------------------------------------------

def test_the_pins_are_rc_translates_and_the_fresh_sets():
    import rc_translate as RT
    assert FB.CANDIDATE_V5_SHA256 == RT.CANDIDATE_V5_CONFIG_SHA256 == FB.candidate_v5_sha256()
    assert FB.LC_VERDICT == (RT.LC_VERDICT_KEY, RT.LC_VERDICT_SHA256) and FB.LC_VERDICT_KIND == RT.LC_VERDICT_KIND
    assert FB.LC_RULE_SHA256 == RT.LC_RULE_SHA256 and FB.LM_VERDICT == (RT.LC_FIRST_VERDICT_KEY, RT.LC_FIRST_VERDICT_SHA256)
    assert FB.SETS["natural"][:2] == F.FINAL_SETS["dm70-fresh-v1-test"] and FB.SETS["fleurs"][:2] == F.FINAL_SETS["fleurs-devtest-fresh-v1"]
    assert FB.SETS["natural"][1].startswith("e637ff87") and FB.SETS["fleurs"][1].startswith("95f3e82b") and FB.SETS["natural"][2] == 2000
    assert FB.SETS["fleurs"][2] == 450 and FB.LC.FROZEN == RT.LC_FROZEN
    LC.check_frozen()                                                      # lever L on this tree is the frozen lever


def test_the_draws_and_pods_hold_the_stored_caches_and_the_cap():
    assert FB.DRAWS == tuple(range(201, 217)) and set(FB.DRAWS) <= set(MPR.TIMED_CACHES) and set(FB.DRAWS) <= set(TV.DRAWS)
    assert sorted(d for v in FB.PODS.values() for d in v) == list(FB.DRAWS) and len(FB.PODS) == 5
    assert FB.PODS_N * FB.L40S_PER_HOUR <= 6. and "reference" in FB.KEPT_FOLDERS and set(MPR.KEPT_FOLDERS) < set(FB.KEPT_FOLDERS)


# ---- the rebinding ---------------------------------------------------------------------------------------------------------------

def test_bound_rebinds_the_engine_and_restores_it_even_on_error():
    keys = list(FB.NAMES) + list(FB.FUNCTIONS) + ["check_preconditions", "smoke_texts"]
    before = {k: getattr(MPR, k) for k in keys}
    with FB.bound() as mod:
        assert mod is MPR and MPR.PREFIX == FB.PREFIX and MPR.FORMS == FB.FORMS and MPR.DRAWS == FB.DRAWS and MPR.PODS == FB.PODS
        assert MPR.selection is FB.selection and MPR.compose_forms is FB.compose_forms and MPR.copy_source is FB.copy_source
        assert MPR.check_preconditions is FB.text_report and MPR.smoke_texts is X.smoke_texts and MPR.KEPT_FOLDERS == FB.KEPT_FOLDERS
    assert all(getattr(MPR, k) is v for k, v in before.items())
    with pytest.raises(RuntimeError):
        with FB.bound():
            raise RuntimeError("x")
    assert all(getattr(MPR, k) is v for k, v in before.items()) and MPR.PREFIX.endswith("/meaning-pack-read")


def test_swapped_restores_on_error():
    ns = types.SimpleNamespace(a=1)
    with pytest.raises(ValueError):
        with FB.swapped(ns, a=2):
            assert ns.a == 2
            raise ValueError
    assert ns.a == 1


# ---- the store ------------------------------------------------------------------------------------------------------------------

TEST_NAME = ("dm70", "0000006-2022.6.14")
DEV_NAME = ("dm70", "0000999-2022.3.1")
NAMES = frozenset({TEST_NAME, ("fleurs", "devtest_1")})


@pytest.mark.parametrize("key", [FB.MIRROR_PREFIX + "raw/raw_videos.tar.gz", FB.MIRROR_PREFIX + "MANIFEST.json", FB.DEV_SET_KEY,
                                 f"{FB.EXT}/plan.json", f"{FB.EXT}/refused.json", f"{FB.EXT}/log.json",
                                 f"{FB.EXT}/landmarks/dm70/{TEST_NAME[1]}.npz", f"{FB.EXT}/states/dm70/{DEV_NAME[1]}.npz",
                                 f"{FB.EXT}/reports/dm70/{DEV_NAME[1]}.json", f"{F.OUT_PREFIX}/protected/c20.json", M.C20[0],
                                 f"{FB.R20}/rater-read-1/w14b-n16-predicted/index.json", f"{FB.R20}/lexical-miss-confirm/draws/draw201/run-draw201.json",
                                 f"{FB.R20}/lexical-miss-confirm/caches/draw201/index.json", f"{FB.R20}/lexical-miss-confirm/inputs/fresh-set.json",
                                 f"{FB.R20}/lexical-miss-read/draws/draw201/run-draw201.json", f"{X.MP_PREFIX}/inputs/fresh-set.json",
                                 f"{X.MP_PREFIX}/draws/draw201/run-draw201.json", f"{F.DM70}/clips/0000006-2022.6.14.mp4",
                                 F.DM70_TRAIN_TSV["srt_data"], F.DM70_SPLIT_TSV["val"], f"{FB.R20}/c20-reserve.json", "x/how2sign_test/a.npz"])
def test_the_store_refuses(key):
    assert not FB.allowed(key, NAMES) and not FB.allowed(key, NAMES, mode="dry-run") or key in FB.DRY_RUN_KEYS


@pytest.mark.parametrize("key", [FB.SETS["natural"][0], FB.SETS["fleurs"][0], FB.EXTRACTION_DONE[0], f"{FB.EXT}/states/dm70/{TEST_NAME[1]}.npz",
                                 f"{FB.EXT}/reports/dm70/{TEST_NAME[1]}.json", f"{FB.EXT}/states/fleurs/devtest_1.npz", FB.LC_VERDICT[0],
                                 FB.LM_VERDICT[0], X.MP_VERDICT[0], f"{FB.PREFIX}/reference/control.json", X.TSTAR_VERDICT[0],
                                 "training-runs/back-translator-kp2d-uwb-ft-v1/best.json"])
def test_the_store_allows_the_reads_inputs(key):
    assert FB.allowed(key, NAMES)


def test_states_need_the_sets_names_and_the_srt_tsvs_need_the_dry_run():
    assert not FB.allowed(f"{FB.EXT}/states/dm70/{TEST_NAME[1]}.npz")              # no names: no state
    assert not FB.allowed(f"{FB.EXT}/states/dm70/{TEST_NAME[1]}.json", NAMES)      # a state is an npz, a report a json
    for key in FB.DRY_RUN_KEYS:
        assert FB.allowed(key, mode="dry-run") and not FB.allowed(key)


def set_body(records):
    return json.dumps(dict(kind="sentence-set", records=records), indent=1, sort_keys=True).encode()


def nat_record(i, text):
    return dict(clip=f"{i + 1:07d}-2022.6.{14 + i // 3}.mp4", video=f"2022.6.{14 + i // 3}", text=text, complete_sentence=i % 2 == 0,
                day="20220614", seconds=4., split="test", week="2022-W24")


def fl_record(i, text):
    return dict(id=f"devtest_{i}", text=text, document=f"doc{i // 2}", signer=f"s{i % 3}", video=f"v{i}.mp4", start=0., end=4., fs_terms=0)


@pytest.fixture
def local_sets(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    nat = [nat_record(i, t) for i, t in enumerate(NAT_TEXTS)]
    fl = [fl_record(i, t) for i, t in enumerate(FL_TEXTS)]
    sets = {}
    for stratum, recs in (("natural", nat), ("fleurs", fl)):
        body = set_body(recs)
        inner.put(FB.SETS[stratum][0], body)
        sets[stratum] = (FB.SETS[stratum][0], hashlib.sha256(body).hexdigest(), len(recs))
    monkeypatch.setattr(FB, "SETS", sets)
    return inner


def test_the_store_loads_names_from_the_pinned_sets_and_refuses_the_rest(local_sets):
    s = FB.Store(local_sets)
    name = nat_record(0, "x")["clip"][:-4]
    local_sets.put(f"{FB.EXT}/states/dm70/{name}.npz", b"s")
    local_sets.put(f"{FB.EXT}/states/dm70/9999999-2022.3.1.npz", b"d")
    assert s.get(f"{FB.EXT}/states/dm70/{name}.npz") == b"s" and ("fleurs", "devtest_0") in s.names
    with pytest.raises(SystemExit):
        s.get(f"{FB.EXT}/states/dm70/9999999-2022.3.1.npz")
    with pytest.raises(SystemExit):                                            # the read never lists the extraction's folders
        s.list(f"{FB.EXT}/states/dm70/")
    with pytest.raises(SystemExit):
        s.put(f"{F.OUT_PREFIX}/inputs/x.json", b"{}")
    assert s.put(f"{FB.PREFIX}/x.json", b"{}")


def test_records_carry_their_clusters_and_names(local_sets):
    recs = FB.load_records(FB.Store(local_sets))
    nat, fl = [r for r in recs if r["stratum"] == "natural"], [r for r in recs if r["stratum"] == "fleurs"]
    assert [r["stratum"] for r in recs] == ["natural"] * len(NAT_TEXTS) + ["fleurs"] * len(FL_TEXTS)
    assert nat[0]["id"] == "dm70-0000001-2022.6.14" and nat[0]["name"] == "0000001-2022.6.14" and nat[0]["video"] == "2022.6.14"
    assert fl[0]["video"] == "doc0" and fl[0]["signer"] == "s0" and fl[0]["name"] == "devtest_0" and fl[0]["group"] == "fleurs"
    assert sum(r["complete_sentence"] for r in nat) == 5


def test_records_refuse_another_count(local_sets, monkeypatch):
    monkeypatch.setitem(FB.SETS, "natural", FB.SETS["natural"][:2] + (3,))
    with pytest.raises(SystemExit, match="not 3"):
        FB.load_records(FB.Store(local_sets))


# ---- the configuration that ships ------------------------------------------------------------------------------------------------

class DictStore:
    def __init__(self, d):
        self.d = d

    def exists(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]


def lc_verdict(**kw):
    return json.dumps(dict(dict(kind=FB.LC_VERDICT_KIND, declared_rule_sha256=FB.LC_RULE_SHA256, void=False, adopted=True,
                                primary=dict(superior=True)), **kw)).encode()


def test_the_base_is_rc0_v5_when_its_switch_stands(monkeypatch):
    monkeypatch.setattr(X, "base_timing", lambda st, declared=None: dict(timing="tstar", rc0="rc0-candidate-v4"))
    lm = b"first"
    monkeypatch.setattr(FB, "LM_VERDICT", (FB.LM_VERDICT[0], hashlib.sha256(lm).hexdigest()))
    good = lc_verdict()
    monkeypatch.setattr(FB, "LC_VERDICT", (FB.LC_VERDICT[0], hashlib.sha256(good).hexdigest()))
    b = FB.base_timing(DictStore({FB.LC_VERDICT[0]: good, FB.LM_VERDICT[0]: lm}))
    assert b["rc0"] == "rc0-candidate-v5" and b["timing"] == "tstar" and b["candidate_v5_sha256"] == FB.CANDIDATE_V5_SHA256
    for bad in (dict(void=True), dict(adopted=False), dict(primary=dict(superior=False)), dict(kind="x"), dict(declared_rule_sha256="0" * 64)):
        raw = lc_verdict(**bad)
        monkeypatch.setattr(FB, "LC_VERDICT", (FB.LC_VERDICT[0], hashlib.sha256(raw).hexdigest()))
        with pytest.raises(SystemExit):
            FB.base_timing(DictStore({FB.LC_VERDICT[0]: raw, FB.LM_VERDICT[0]: lm}))
    monkeypatch.setattr(FB, "LC_VERDICT", (FB.LC_VERDICT[0], hashlib.sha256(good).hexdigest()))
    with pytest.raises(SystemExit):                                            # the cited first verdict with other bytes
        FB.base_timing(DictStore({FB.LC_VERDICT[0]: good, FB.LM_VERDICT[0]: b"other"}))
    monkeypatch.setattr(FB, "CANDIDATE_V5_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="candidate v5"):
        FB.base_timing(DictStore({FB.LC_VERDICT[0]: good, FB.LM_VERDICT[0]: lm}))


# ---- forms ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", NAT_TEXTS)
def test_the_record_holds_the_official_form_at_the_official_frames(text):
    rec = FB.timing_record(text, RES, BUNDLE, "tstar")
    off, o = rec["official"], rec["forms"][FB.OFFICIAL]
    assert list(rec["forms"]) == list(FB.FORMS) and FB.check_timing(rec) == []
    assert o["words"] == off["words"] == M.selection(text, RES["r10"], RES["options"]["O"])[1] and o["frames"] == off["frames"]
    assert o["frames"] == TV.official_frames(BUNDLE, text) and all(g is None for g in o["groups"])
    with X.bound():                                                         # R+P and R+P+L exactly as the lexical-miss read times them
        lm = MPR.timing_record(text, RES, BUNDLE, "tstar")
    for f in FB.TIMED:
        assert rec["forms"][f] == lm["forms"][f]
    assert set(rec["coverage"]) == set(FB.FORMS) and rec["coverage"][FB.V5]["signed"] >= rec["coverage"][FB.V4]["signed"]
    assert MPR.FORMS == ("R", "R+P", "R+P+C", "R+P+S")                       # restored


def test_l_changes_the_conference_sentence_only_in_v5():
    rec = FB.timing_record("The conference was big.", RES, BUNDLE, "tstar")
    assert FB.p_changes(rec) and "meeting" in rec["forms"][FB.V5]["words"] and "meeting" not in rec["forms"][FB.OFFICIAL]["words"]


@pytest.mark.parametrize("field,value,miss", [("frames", 1, "official: not at the official frames"), ("vt_frames", 1, "official: not at the official frames"),
                                              ("words", ["dog"], "official: not the official words"), ("groups", [1], "official: a spelled word")])
def test_the_timing_check_catches_an_official_form_off_its_rule(field, value, miss):
    rec = FB.timing_record("She said we will go home.", RES, BUNDLE, "tstar")
    o = dict(rec["forms"][FB.OFFICIAL])
    o[field] = value if field != "frames" else o["frames"] + value
    if field == "vt_frames":
        o[field] = o["frames"] + 1
    if field == "groups":
        o[field] = [1] + o["groups"][1:]
    bad = dict(rec, forms=dict(rec["forms"], **{FB.OFFICIAL: o}))
    assert miss in FB.check_timing(bad)


def test_the_timing_check_keeps_the_t_star_rule_on_v4_and_v5():
    rec = FB.timing_record("The conference was big.", RES, BUNDLE, "tstar")
    v5 = dict(rec["forms"][FB.V5], frames=rec["forms"][FB.V5]["frames"] + 3)
    assert any("R+P+L" in m for m in FB.check_timing(dict(rec, forms=dict(rec["forms"], **{FB.V5: v5}))))
    assert FB.check_timing(dict(rec, forms={f: rec["forms"][f] for f in FB.TIMED})) == ["not the read's forms"]


def form(words, frames=100, groups=None):
    return dict(words=list(words), groups=groups or [None] * len(words), frames=frames)


def test_the_official_form_is_never_a_copy_and_v5_copies_v4_where_equal():
    s = dict(forms={FB.V4: form(["go"]), FB.V5: form(["go"]), FB.OFFICIAL: form(["go"])})
    assert [FB.copy_source(s, f) for f in FB.FORMS] == [None, FB.V4, None]
    s = dict(forms={FB.V4: form(["go"]), FB.V5: form(["go", "home"]), FB.OFFICIAL: form(["go", "home"])})
    assert [FB.copy_source(s, f) for f in FB.FORMS] == [None, None, None]
    with FB.bound():
        assert MPR.read_plan([s, dict(forms={FB.V4: form(["go"]), FB.V5: form(["go"]), FB.OFFICIAL: form(["go"])})]) == \
            {FB.V4: [0, 1], FB.V5: [0], FB.OFFICIAL: [0, 1]}


def test_compose_filters_v4_and_v5_but_never_the_official_form(monkeypatch):
    import signtranslator.generation.composition_v2 as CV
    calls = []
    monkeypatch.setattr(FB, "_MPR_COMPOSE_AT", lambda b, r, st, words, groups, frames, margin, sample_id: (dict(w=tuple(words), f=frames),
                                                                                                           dict(frames=frames, fit="fitted", cores=[], windows=[])))
    monkeypatch.setattr(CV, "finger_filter_state", lambda st, hz, order: calls.append(st) or dict(st, filtered=True))
    s = dict(forms={FB.V4: form(["go"]), FB.V5: form(["go"]), FB.OFFICIAL: form(["go"])})
    plan = dict(base_options=["--core-margin", "0.1"], finger=[5., 4])
    out, rec = FB.compose_forms(BUNDLE, RES, {}, [s], plan, None)
    assert out[FB.V4][0].get("filtered") and out[FB.V5][0].get("filtered") and not out[FB.OFFICIAL][0].get("filtered")
    assert len(calls) == 1 and rec[FB.OFFICIAL][0]["filtered"] is False and rec[FB.V4][0]["filtered"] is True


# ---- the maps ----------------------------------------------------------------------------------------------------------------------

def test_text_maps_are_the_timed_reads_when_no_text_repeats():
    kinds = ["natural"] * 9 + ["fleurs"] * 4
    texts = [f"text {i}" for i in range(13)]
    assert FB.text_maps(kinds, texts=texts) == tuple(map(list, TV.stratum_maps(kinds))) or \
        list(FB.text_maps(kinds, texts=texts)) == [list(x) for x in TV.stratum_maps(kinds)]


@pytest.mark.parametrize("seed", range(5))
def test_text_maps_never_pair_a_sentence_with_its_own_text(seed):
    from round20_lib import text_key
    kinds = ["natural"] * 6 + ["fleurs"] * 8
    texts = [f"n {i}" for i in range(6)] + ["a", "a", "a", "b", "b", "c", "d", "a"]
    perm, nxt = FB.text_maps(kinds, seed, texts=texts)
    for i, k in enumerate(kinds):
        assert kinds[perm[i]] == k and kinds[nxt[i]] == k and perm[i] != i
        assert text_key(texts[perm[i]]) != text_key(texts[i]) and text_key(texts[nxt[i]]) != text_key(texts[i])
    assert sorted(perm) == list(range(len(kinds)))


def test_text_maps_hold_whenever_no_text_holds_more_than_half_its_stratum():
    import random
    rng = random.Random(0)
    for _ in range(400):
        n = rng.randint(4, 14)
        texts = [rng.choice("abcdef") for _ in range(n)]
        if max(texts.count(t) for t in set(texts)) > n / 2:
            continue
        perm, nxt = FB.text_maps(["fleurs"] * n, rng.randint(0, 3), texts=texts)
        assert sorted(perm) == list(range(n)) and all(texts[perm[i]] != texts[i] and texts[nxt[i]] != texts[i] for i in range(n))


def test_text_maps_refuse_a_stratum_of_one_repeated_text_with_another():
    with pytest.raises(SystemExit, match="derangement"):
        FB.text_maps(["fleurs"] * 4, texts=["a", "a", "a", "b"])


def test_read_subsets_uses_the_text_maps_and_restores_the_timed_reads(monkeypatch):
    seen = {}

    def fake(store, forms, todo, texts, device, template, kinds):
        seen["maps"] = TV.stratum_maps(kinds)
        return {}
    monkeypatch.setattr(TV, "read_subsets", fake)
    FB.read_subsets(None, {}, {}, ["a", "a", "b", "c"], "cpu", None, ["fleurs"] * 4)
    assert seen["maps"] == FB.text_maps(["fleurs"] * 4, texts=["a", "a", "b", "c"]) and seen["maps"][0][0] in (2, 3) and seen["maps"][0][1] in (2, 3)
    assert TV.stratum_maps is FB._TV_STRATUM_MAPS


# ---- the reference control ------------------------------------------------------------------------------------------------------

def ref_row(i, frames=120, real_blank=.2, blank_own=.2, env=True, own=.5):
    row = dict(id=f"r{i}", stratum="natural", official_frames=100,
               real=dict(own=own, deranged=.3, blank_own=real_blank, frames=frames, hypothesis="we go home", recall=.4, recall_mismatched=.1,
                         wrist={"raw": {"pooled": 1.1, "left": 1.2, "right": 1.0}, "3hz": {"pooled": .9, "left": 1., "right": .8}}),
               blank=dict(own=blank_own, deranged=.25, blank_own=real_blank, frames=frames, hypothesis="the", recall=0., recall_mismatched=0.,
                          wrist={"raw": {"pooled": None, "left": None, "right": None}, "3hz": {"pooled": None, "left": None, "right": None}}))
    if env:
        row["env"] = dict(frames=100, own=.2)
    return row


def test_the_reference_control_holds_and_catches_each_break():
    recs = [dict(id=f"r{i}") for i in range(3)]
    man = [[f"r{i}", "k", "s", 120] for i in range(3)]
    assert FB.reference_control(dict(rows=[ref_row(i) for i in range(3)]), recs, man, smoke=False) == []
    for bad, miss in ((dict(frames=121), "real not at its recorded frames"), (dict(blank_own=.21), "not the real length's blank"),
                      (dict(env=False), "no environment reading"), (dict(own=None), "a likelihood is missing")):
        rows = [ref_row(i) for i in range(3)]
        rows[1] = ref_row(1, **bad)
        if bad == dict(frames=121):
            rows[1]["blank"]["frames"] = 121
        assert any(miss in m for m in FB.reference_control(dict(rows=rows), recs, man, smoke=False)), bad
    assert FB.reference_control(dict(rows=[ref_row(0)]), recs, man, smoke=False) == ["not the sentences in order"]


def test_the_reference_forms_read_real_and_blank_at_its_length(monkeypatch):
    import evaluate_text_to_motion as E
    st = types.SimpleNamespace(timestamps=np.arange(120) / 24.)
    monkeypatch.setattr(E, "load_state", lambda store, key, sha: st)
    monkeypatch.setattr(FB.S, "blank_of", lambda template, frames: ("blank", frames))
    recs = [dict(id=f"r{i}", official_frames=100 + i) for i in range(3)]
    forms, todo = FB.reference_forms(None, recs, [[f"r{i}", "k", "s", 120] for i in range(3)], None, smoke=False)
    assert forms[FB.BLANK] == [("blank", 120)] * 3 and forms["env"] == [("blank", 100), ("blank", 101), ("blank", 102)]
    assert todo == {FB.REAL: [0, 1, 2], FB.BLANK: [0, 1, 2], "env": [0, 1, 2]}
    with pytest.raises(SystemExit, match="frames"):
        FB.reference_forms(None, recs, [[f"r{i}", "k", "s", 121] for i in range(3)], None, smoke=False)


# ---- the report on synthetic draws --------------------------------------------------------------------------------------------

WR = {"raw": {"pooled": 1.62, "left": 1.69, "right": 1.55}, "3hz": {"pooled": 1.2, "left": 1.3, "right": 1.1}}


def synth(n_nat=10, n_fl=6, *, v5=.04, off=-.02, real=.3, draw_sd=.004, seed=0, env=.2, wrist_shift=0., draws=None):
    """Synthetic draws and reference: on the sentences L changes (odd natural sentences) R+P+L's own likelihood is R+P's + ``v5``; the
    official form's is R+P's + ``off``; real's margin is ``real`` (+ 0.02 on odd sentences); every blank reads 0.2. The hypotheses are the
    reference's first words."""
    rng = np.random.default_rng(seed)
    draws = draws or FB.DRAWS
    texts = NAT_TEXTS[:n_nat] + FL_TEXTS[:n_fl]
    records = [dict(id=f"n{i}", text=t, video=f"e{i // 3}", stratum="natural", complete_sentence=i % 2 == 0) for i, t in enumerate(texts[:n_nat])]
    records += [dict(id=f"f{i}", text=t, video=f"d{i // 2}", stratum="fleurs", signer=f"s{i % 3}") for i, t in enumerate(texts[n_nat:])]
    shards = {}
    for k in draws:
        d = rng.normal(0, draw_sd)
        rows = []
        for i, r in enumerate(records):
            changed = r["stratum"] == "natural" and i % 2 == 1
            base = .3 + d + .01 * (i % 4)
            words = {FB.V4: ["go"], FB.V5: ["go", "home"] if changed else ["go"], FB.OFFICIAL: ["go"]}
            own = {FB.V4: base, FB.V5: base + (v5 if changed else 0.), FB.OFFICIAL: base + off}
            fr = {f: dict(words=words[f], groups=[None] * len(words[f]), frames=100, own=own[f], deranged=own[f] - .05, blank_own=.2, tokens=8,
                          recall=.4 if f != FB.OFFICIAL else .35, recall_mismatched=.1,
                          hypothesis=" ".join(r["text"].lower().split()[:2 + (f == FB.V5 and changed)]),
                          wrist={rate: {s: v + (wrist_shift if f == FB.V5 and changed else 0.) for s, v in sides.items()} for rate, sides in WR.items()})
                  for f in FB.FORMS}
            rows.append(dict(id=r["id"], stratum=r["stratum"], official_frames=100, forms=fr))
        shards[k] = dict(rows=rows, plan_sha256="P", entries_sha256="E")
    controls = {k: dict(reproduced=True, rule_sha256="D" * 64, code_digest=FB.code_digest(), plan_sha256="P") for k in draws}
    ref_rows = []
    for i, r in enumerate(records):
        row = ref_row(i, own=.2 + real + (.02 if i % 2 else 0.))           # real's margin: ``real``, + 0.02 on odd sentences (L's)
        row.update(id=r["id"], stratum=r["stratum"])
        row["real"]["hypothesis"] = " ".join(r["text"].lower().split()[:4])
        if i < FB.ENV_CHECK:
            row["env"] = dict(frames=100, own=env)
        ref_rows.append(row)
    sets = {s: FB.pin_of(s)[1] for s in FB.STRATA}
    reference = dict(rows=ref_rows, rule_sha256="D" * 64, declared_rule_sha256="D" * 64, code_digest=FB.code_digest(),
                     reference_states_sha256=FB.REFERENCE_STATES_SHA, sets=sets, smoke=False)
    ref_control = dict(reproduced=True, code_digest=FB.code_digest(), smoke=False)
    units = FB.sentence_units(records, RES)
    return dict(shards=shards, controls=controls, records=records, reference=reference, ref_control=ref_control, units=units)


def run_report(s, boot=200, monkeypatch=None, **over):
    sizes = {"natural": sum(r["stratum"] == "natural" for r in s["records"]), "fleurs": sum(r["stratum"] == "fleurs" for r in s["records"])}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FB, "SETS", {k: (v[0], v[1], sizes[k]) for k, v in FB.SETS.items()})
        for k, v in over.items():
            mp.setattr(FB, k, v)
        with FB.bound():
            return FB.report(dict(_sha256="P"), s["shards"], s["controls"], s["records"], s["reference"], s["ref_control"], declared="D" * 64,
                             entries=dict(_sha256="E"), units=s["units"], boot=boot)


@pytest.fixture(scope="module")
def base_report():
    return run_report(synth())


def test_the_report_is_report_only_and_names_every_form(base_report):
    o = base_report
    assert o["void"] is False and o["report_only"] is True and o["adopts"] is None and o["outcome"] == FB.NOT_DECIDED
    assert "adopted" not in o and set(o["strata"]) == {"natural", "complete_sentence", "fleurs", "l_changes"}
    nat = o["strata"]["natural"]
    assert set(nat["levels"]) == set(FB.REPORT_FORMS) and set(nat["differences"]) == {f"{a} minus {b}" for a, b in FB.PAIRS}
    assert nat["sentences"] == 10 and nat["clusters"] == 4 and nat["l_changes"] == 5 and o["strata"]["l_changes"]["sentences"] == 5
    assert o["strata"]["fleurs"]["clusters"] == 3 and set(o["fleurs_by_interpreter"]) == {"s0", "s1", "s2"}


def test_v5_minus_v4_is_the_constructed_shift_on_the_changed_sentences(base_report):
    d = base_report["strata"]["l_changes"]["differences"][f"{FB.V5} minus {FB.V4}"]["margin"]
    assert d["difference"] == pytest.approx(.04, abs=1e-9) and d["ci95"][0] == pytest.approx(.04, abs=1e-9)
    nat = base_report["strata"]["natural"]["differences"][f"{FB.V5} minus {FB.V4}"]["margin"]
    assert nat["difference"] == pytest.approx(.02, abs=1e-9)                         # half the natural set changes
    assert base_report["headline"]["v5_minus_v4"]["margin"] == nat


def test_real_and_blank_carry_no_draw_variance_and_blank_margin_is_zero(base_report):
    lv = base_report["strata"]["natural"]["levels"]
    assert lv[FB.REAL]["margin"]["value"] == pytest.approx(.31) and lv[FB.BLANK]["margin"]["value"] == pytest.approx(0.)
    assert base_report["strata"]["l_changes"]["levels"][FB.REAL]["margin"]["value"] == pytest.approx(.32)
    rb = base_report["strata"]["l_changes"]["differences"][f"{FB.REAL} minus {FB.BLANK}"]["margin"]
    assert rb["difference"] == pytest.approx(.32) and rb["ci95"][0] == pytest.approx(.32) and rb["t"]["se"] == 0.
    assert lv[FB.BLANK]["wrist"]["raw"]["pooled"]["value"] is None and lv[FB.REAL]["wrist"]["raw"]["left"]["span_side"] == "inside"


def test_the_gap_share_is_the_margin_over_real(base_report):
    g = base_report["strata"]["natural"]["gap_share"]
    lv = base_report["strata"]["natural"]["levels"]
    assert g[FB.V4]["margin"]["value"] == pytest.approx(lv[FB.V4]["margin"]["value"] / .31, abs=1e-4)
    assert g[FB.V5]["margin"]["value"] > g[FB.V4]["margin"]["value"] > g[FB.OFFICIAL]["margin"]["value"]
    for f in FB.GAP_FORMS:
        assert g[f]["bleu"]["denominator_positive"] and 0 <= g[f]["bleu"]["value"] <= 1


def test_levels_use_the_twoway_bootstrap_with_cluster_resamples():
    s = synth()
    idx = [i for i, r in enumerate(s["records"]) if r["stratum"] == "natural"]
    rs = M.resamples(len(FB.DRAWS), [s["records"][i]["video"] for i in idx], 300)
    D = FB.matrix(s["shards"], s["reference"], FB.V5, "margin", idx)
    tw = M.twoway(D, rs, level=FB.ALPHA)
    sm = FB.summary(FB.mean_point(D), FB.boot_means(D, rs))
    assert sm["lower_adjusted"] == tw["lower_adjusted"] and sm["ci95"] == tw["ci95"] and sm["value"] == tw["difference"]
    hyps = {f: FB.hypotheses(s["shards"], s["reference"], f, idx) for f in (FB.V5, FB.V4)}
    refs = [s["records"][i]["text"] for i in idx]
    a, b = FB.bleu_means(hyps[FB.V5], refs, rs), FB.bleu_means(hyps[FB.V4], refs, rs)
    assert a[0] - b[0] == pytest.approx(M.twoway_bleu(hyps[FB.V5], hyps[FB.V4], refs, rs, level=FB.ALPHA)["difference"], abs=1e-4)


def test_the_wrist_guard_is_the_l_confirm_rules_guard(monkeypatch):
    s = synth(draws=X.DRAWS, wrist_shift=.01)
    idx = [i for i, r in enumerate(s["records"]) if r["stratum"] == "natural"]
    monkeypatch.setattr(FB, "DRAWS", X.DRAWS)
    rs = MPR.resamples_of(s["records"], idx, 500)
    mine = FB.wrist_guard(s["shards"], s["reference"], s["records"], FB.V5, FB.V4, idx, rs)
    theirs = LC.wrist_guard(s["shards"], s["records"], FB.V5, FB.V4, idx, boot=500)
    for rate in ("raw", "3hz"):
        for side in FB.WRIST_SIDES:
            a, b = mine["readings"][rate][side], theirs["readings"][rate][side]
            assert {k: a[k] for k in ("base", "base_side", "difference", "lower", "upper", "margin", "holds")} == \
                {k: b[k] for k in ("base", "base_side", "difference", "lower", "upper", "margin", "holds")}
    assert mine["holds"] == theirs["passes"] and mine["report_only"] is True


def test_the_wrist_guard_is_reported_never_deciding():
    o = run_report(synth(wrist_shift=.2))
    g = o["strata"]["l_changes"]["wrist_guard"][f"{FB.V5} against {FB.V4}"]
    assert g["holds"] is False and o["void"] is False and "adopted" not in o and all(not r["decides"] for r in g["readings"]["raw"].values())


@pytest.mark.parametrize("change,reason", [(dict(env=.25), "another environment"), (dict(ref_control=dict(reproduced=False)), "reference control"),
                                           (dict(reference=None), "not stored"), (dict(ref_rule="E" * 64), "another rule"),
                                           (dict(ref_smoke=True), "smoke"), (dict(ref_states="0" * 64), "other states")])
def test_the_report_is_void_on_any_reference_break(change, reason):
    s = synth(env=change.get("env", .2))
    if "ref_control" in change:
        s["ref_control"] = dict(s["ref_control"], **change["ref_control"])
    if "reference" in change:
        s["reference"] = None
    if "ref_rule" in change:
        s["reference"]["rule_sha256"] = change["ref_rule"]
    if "ref_smoke" in change:
        s["reference"]["smoke"] = True
    if "ref_states" in change:
        s["reference"]["reference_states_sha256"] = change["ref_states"]
    o = run_report(s)
    assert o["void"] is True and any(reason in r for r in o["void_reasons"]) and "strata" not in o


def test_the_report_is_void_on_a_draw_break_and_refuses_a_missing_draw():
    s = synth()
    s["controls"][FB.DRAWS[3]]["reproduced"] = False
    assert run_report(s)["void"] is True
    s = synth()
    del s["shards"][FB.DRAWS[-1]], s["controls"][FB.DRAWS[-1]]
    with pytest.raises(SystemExit, match="not final"):
        run_report(s)
    s = synth()
    s["controls"][FB.DRAWS[0]]["rule_sha256"] = "E" * 64
    with pytest.raises(SystemExit, match="not the declared"):
        run_report(s)


def test_content_word_recall_is_reported_for_every_form(base_report):
    lv = base_report["strata"]["natural"]["levels"]
    assert all(lv[f]["content_word_recall"]["words"] > 0 for f in FB.REPORT_FORMS)
    assert lv[FB.REAL]["content_word_recall"]["value"] >= lv[FB.V4]["content_word_recall"]["value"]
    assert "signed_exact" in lv[FB.V4]["content_word_recall_by_status"] and "content_word_recall_by_status" not in lv[FB.REAL]


# ---- power -------------------------------------------------------------------------------------------------------------------------

def test_the_simulation_resolves_a_large_shift_and_not_none():
    clusters = [i // 4 for i in range(120)]
    changed = [i % 2 for i in range(120)]
    big = FB.simulate(clusters=clusters, changed=changed, draws=8, truth=.2, sd=.2, draw_sd=.01, rho=.2, reps=40, boot=200)
    none = FB.simulate(clusters=clusters, changed=changed, draws=8, truth=0., sd=.2, draw_sd=.01, rho=.2, reps=40, boot=200)
    assert big["resolved"] > .9 and big["changed_resolved"] > .9 and none["resolved"] < .2 and big["changed"] == 60


def test_calibration_recovers_the_sentence_sd():
    structure = dict(clusters=[i // 3 for i in range(300)], changed=[i % 2 for i in range(300)])
    truth_sd = .25
    sim = FB.simulate(clusters=structure["clusters"], changed=structure["changed"], draws=16, truth=0., sd=truth_sd, draw_sd=.02, rho=.2,
                      reps=60, boot=300)
    lc = dict(draws=16, changed_se=sim["se_changed"], natural_per_draw=list(np.random.default_rng(1).normal(0, .02 * .5, 16)))
    cal = FB.calibrate(lc, structure, rho=.2, reps=60, boot=300)
    assert cal["sd"] == pytest.approx(truth_sd, rel=.2) and cal["share"] == .5


def test_the_cost_arithmetic():
    dry = dict(reads_total=6000, extra=300, sets={"natural": dict(records=2000), "fleurs": dict(records=450)})
    c = FB.cost(dry)
    assert c["extra_cache_hours_per_draw"] == round(300 * 16 / 2892, 2) and c["hours_per_draw"][0] == round(6000 * 1.8 / 3600 + 300 * 16 / 2892, 2)
    assert c["reference_hours"][1] == round((2 * 2450 + 64) * 2.6 / 3600, 2) and c["rate_per_hour"] == 5.45 and c["draws"] == 16
    assert c["wall_hours_busiest_pod"][0] == round(4 * (6000 * 1.8 / 3600 + 300 * 16 / 2892) + .6, 1) and c["smoke_hours"] == 3.6
    assert c["l40s_hours"][0] == round(16 * (6000 * 1.8 / 3600 + 300 * 16 / 2892) + (2 * 2450 + 64) * 1.8 / 3600 + 3.6, 1)


# ---- the SRT check ---------------------------------------------------------------------------------------------------------------

def test_the_srt_check_counts_episode_caption_and_span(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    man = "video_name\tduration\tcaption\n" + "\n".join(f"{i + 1:07d}-2022.6.14.mp4\t{2.0 + (i == 1) * .3}\tcap {i}" for i in range(3)) + "\n"
    srt = "video_name\tstart\tend\tcaption\n" + "\n".join(f"2022.6.14\t00:00:0{i},000\t00:00:0{i + 2},000\tcap {i}" for i in range(3)) + "\n"
    objs = []
    for key, body in ((F.DM70_TRAIN_TSV["manifest"], man), (F.DM70_TRAIN_TSV["srt_data"], srt)):
        inner.put(key, body.encode())
        objs.append(dict(key=key, sha256=hashlib.sha256(body.encode()).hexdigest()))
    mbody = json.dumps(dict(objects=objs)).encode()
    inner.put(F.DM70_MANIFEST[0], mbody)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(F, "DM70_MANIFEST", (F.DM70_MANIFEST[0], hashlib.sha256(mbody).hexdigest()))
        recs = [dict(stratum="natural", name=f"{i + 1:07d}-2022.6.14", video="2022.6.14", text=f"cap {i}") for i in range(3)]
        out = FB.srt_check(FB.Store(inner, "dry-run"), recs)
    assert out["clips"] == 3 and out["episode_matches"] == 3 and out["caption_matches"] == 3 and out["span_within_50ms"] == 2
    assert out["span_minus_duration_abs_max"] == pytest.approx(.3)
    with pytest.raises(SystemExit):
        FB.srt_check(FB.Store(inner), recs)                                       # read mode never opens the TSVs


# ---- end to end: every job step through main() against a local directory store ------------------------------------------------

def _e2e(tmp_path, monkeypatch):
    """A local store and patches standing in for R2, the GPU and the instruments: composition and reads return fixed values; everything
    else (records, timing records, entries, plan, control, preflight, start markers, uploads, recovery, the reference and its control, the
    report) is the read's own code."""
    from signtranslator.data.text_motion_dataset import DirectoryStore
    import parent_controls as PC
    import stacked_read as S
    import timing_floor_cap_read as TFC
    import vocab_gate as G
    inner = DirectoryStore(tmp_path / "s")
    store = FB.Store(inner)
    sampling = TX.pin_sampling_path(tmp_path / "pinned", monkeypatch)       # the sampling path the read ran (13ea125)
    monkeypatch.setattr(FB, "open_store", lambda spec, mode="read": FB.Store(inner, mode))
    nat = [nat_record(i, t) for i, t in enumerate(NAT_TEXTS)]
    fl = [fl_record(i, t) for i, t in enumerate(FL_TEXTS)]
    sets = {}
    for stratum, recs in (("natural", nat), ("fleurs", fl)):
        body = set_body(recs)
        inner.put(FB.SETS[stratum][0], body)
        sets[stratum] = (FB.SETS[stratum][0], hashlib.sha256(body).hexdigest(), len(recs))
    monkeypatch.setattr(FB, "SETS", sets)
    done = json.dumps(dict(kind="dm70-fresh-v1-extraction", test=len(nat))).encode()
    inner.put(FB.EXTRACTION_DONE[0], done)
    monkeypatch.setattr(FB, "EXTRACTION_DONE", (FB.EXTRACTION_DONE[0], hashlib.sha256(done).hexdigest()))
    frames = {}
    for stratum, recs in (("natural", nat), ("fleurs", fl)):
        for i, r in enumerate(recs):
            name = FB.state_name(stratum, r)
            group = FB.GROUP[stratum]
            sk = f"{FB.EXT}/states/{group}/{name}.npz"
            inner.put(sk, b"state" + name.encode())
            frames[f"{'dm70' if stratum == 'natural' else 'fleurs'}-{name}"] = 96 + i
            inner.put(f"{FB.EXT}/reports/{group}/{name}.json", json.dumps(dict(status="converted", state_key=sk, frames=96 + i, hand_presence=.9,
                                                                               state_sha256=hashlib.sha256(b"state" + name.encode()).hexdigest())).encode())
    records = FB.load_records(store)
    monkeypatch.setattr(FB, "REFERENCE_STATES_SHA", FB.manifest_sha256(FB.reference_manifest(store, records)))
    manifest = dict(records=[dict(corpus=G.H2S, partition="train", signer_component="c02", text=t, sign=f"h{i}",
                                  continuous=dict(state_key=f"h2s/h{i}.npz", state_sha256="x")) for i, t in enumerate(NAT_TEXTS)])
    res = dict(RES, manifest=manifest, union=dict(TX.UNION, fix_targets_sha256="u"))
    monkeypatch.setattr(MPR, "resources", lambda st: res)
    monkeypatch.setattr(S, "bundle", lambda st, r: BUNDLE)
    monkeypatch.setattr(TFC, "check_bundle", lambda b: None)
    monkeypatch.setattr(FB, "base_timing", lambda st, declared=None: dict(timing="tstar", rc0="rc0-candidate-v5"))
    monkeypatch.setattr(FB, "check_declared", lambda sha_, rule=None: sha_)
    monkeypatch.setattr(PC, "check_gpu", lambda gpu: None)
    held = {"stacked": {"go": 1.2, "home": 1.5}, "timed": {"rice": 1.}}
    monkeypatch.setattr(MPR, "cached_lists", lambda st: held)
    monkeypatch.setattr(MPR, "stored_caches", lambda st, ds: {str(k): dict(stacked=f"{k:064d}", timed=MPR.TIMED_CACHES[k]) for k in ds})
    monkeypatch.setattr(M, "gates", lambda st: ({}, {}, dict(fix_targets_sha256="u")))
    recipe = dict(mix_key=G.R10[0], mix_sha256=G.R10[1], checkpoint_key=G.W14B[0], generator_mix_sha256=G.R14B[1],
                  recognizer_run="sign-recognizer-v3d", guidance=1.5, part_temperature=dict(body=1.1), no_decoder_gains=False)
    extra_lists = {}

    def load(st, key, sha_):
        k = int(re.search(r"draw(\d+)", key).group(1)) if "draw" in key else 201
        smoke = "/smoke/" in key
        part = "stacked" if key.startswith(S.PREFIX) else "timed" if "timed" in key else "extra"
        entries = sorted(held[part]) if part != "extra" else extra_lists["smoke" if smoke else "read"]
        settings = dict(recipe, draw=k, samples=4 if (smoke and part == "extra") else 16,
                        entries_file=MPR.TIMED_EXTRA[1] if part == "timed" else extra_lists.get("smoke_sha" if smoke else "read_sha", "x"))
        return {}, dict(settings=settings, entries=[dict(entry=e) for e in entries])
    monkeypatch.setattr(S, "load_cache_states", load)
    monkeypatch.setattr(S, "blank_template", lambda st, m: None)

    def compose(b, r, states, sentences, plan, template):
        forms, recs = {f: [] for f in FB.FORMS}, {f: [] for f in FB.FORMS}
        for s in sentences:
            for f in FB.FORMS:
                w = s["forms"][f]
                cores = MPR.plan_cores(w["weights"], w["groups"], s["gap_ratio"], w["frames"]) if w["words"] else []
                forms[f].append(None)
                recs[f].append(dict(frames=w["frames"], fit="fitted", cores=cores, windows=list(w["cores"]), words=list(w["words"]),
                                    groups=list(w["groups"]), empty=not w["words"], filtered=f != FB.OFFICIAL))
        return forms, recs
    monkeypatch.setattr(FB, "compose_forms", compose)
    wrist = {"raw": {"pooled": 1.6, "left": 1.7, "right": 1.5}, "3hz": {"pooled": 1.2, "left": 1.3, "right": 1.1}}
    env = dict(own=.2)

    def reads(st, forms, todo, txts, device, template, kinds):
        out = {f: [None] * len(txts) for f in forms}
        for f, idx in todo.items():
            for i in idx:
                own = dict(**{FB.V4: .3, FB.V5: .32, FB.OFFICIAL: .28, FB.REAL: .6, FB.BLANK: .2, "env": env["own"]}).get(f, .3)
                out[f][i] = dict(hypothesis=" ".join(txts[i].lower().split()[:3 if f != FB.BLANK else 1]), own=own, deranged=own - .05, tokens=8,
                                 blank_own=.2, recall=.5 if f != FB.BLANK else 0., recall_mismatched=.1 if f != FB.BLANK else 0.,
                                 wrist=wrist, **({"frames": forms[f][i]["frames"]} if isinstance(forms[f][i], dict) else {}))
        return out
    monkeypatch.setattr(FB, "read_subsets", reads)

    def ref_forms(st, recs, man, template, *, smoke):
        n = len(recs)
        fr = [m[3] for m in man] if man else [100] * n
        forms = {FB.REAL: [dict(frames=x) for x in fr], FB.BLANK: [dict(frames=x) for x in fr],
                 "env": [dict(frames=r["official_frames"]) for r in recs[:FB.ENV_CHECK]] + [None] * max(0, n - FB.ENV_CHECK)}
        return forms, {FB.REAL: list(range(n)), FB.BLANK: list(range(n)), "env": list(range(min(n, FB.ENV_CHECK)))}
    monkeypatch.setattr(FB, "reference_forms", ref_forms)
    calls = []
    monkeypatch.setattr(TFC, "run_smoke_check", lambda a: calls.append(TFC.open_store("x")) or 0)
    loaded = []
    monkeypatch.setattr(FB, "check_state_loader", lambda st, recs, man: loaded.append(len(man)))

    def main(*argv):
        return FB.main(list(argv) + ["--store", "dir:unused"])
    return types.SimpleNamespace(store=store, inner=inner, main=main, extra_lists=extra_lists, calls=calls, env=env, frames=frames, loaded=loaded,
                                 sampling=sampling)


def run_end_to_end(tmp_path, monkeypatch, capsys, *, env_own=.2):
    e = _e2e(tmp_path, monkeypatch)
    DECLARED = hashlib.sha256(FB.RULE.read_bytes()).hexdigest()
    w = tmp_path / "w"
    w.mkdir()
    D = FB.PREFIX
    assert e.main("inputs", "--expect-gpu", "NVIDIA_L40S", "--set-file", str(w / "set.json")) == 0 and e.loaded == [len(NAT_TEXTS) + len(FL_TEXTS)]

    # the smoke: smoke check, entries, plan, a 4-sample extra cache, one draw, its control, its upload
    assert e.main("smoke-check", "--output-file", str(w / "sc.json")) == 0 and e.calls and e.calls[0].__class__ is FB.Store
    sm = w / "smoke"
    sm.mkdir()
    assert e.main("entries", "--smoke", "--output-file", str(sm / "entries.json"), "--extra-file", str(sm / "extra.json")) == 0
    e.extra_lists["smoke"] = sorted(json.loads((sm / "extra.json").read_text())["entries"])
    assert e.main("plan", "--smoke", "--output-file", str(sm / "plan.json")) == 0
    xs = f"{D}/smoke/cache-r/index.json"
    e.inner.put(xs, b"{}")
    sha = hashlib.sha256(b"{}").hexdigest()
    assert e.main("run-draw", "--draw", "201", "--plan", str(sm / "plan.json"), "--entries", str(sm / "entries.json"), "--extra-cache-key", xs,
                  "--extra-cache-sha256", sha, "--output-dir", str(sm / "draw201"), "--device", "cpu", "--smoke") == 0
    assert e.main("control", "--draw", "201", "--plan", str(sm / "plan.json"), "--entries", str(sm / "entries.json"), "--dir",
                  str(sm / "draw201"), "--output-file", str(sm / "draw201" / "control.json"), "--smoke") == 0
    assert json.loads((sm / "draw201" / "control.json").read_text())["reproduced"] is True
    assert e.main("upload", "--out-dir", str(sm), "--prefix", f"{D}/smoke/r") == 0

    # the declared read: entries and plan stored, every pod's preflight, start, draws, controls, uploads; pod 1 recovers a seen draw
    E = w / "inputs"
    E.mkdir()
    assert e.main("entries", "--output-file", str(E / "entries.json"), "--extra-file", str(E / "extra.json"), "--store-key",
                  f"{D}/inputs/entries.json", "--extra-key", f"{D}/inputs/extra.json") == 0
    entries = json.loads((E / "entries.json").read_text())
    assert [s["stratum"] for s in entries["sentences"]] == ["natural"] * len(NAT_TEXTS) + ["fleurs"] * len(FL_TEXTS)
    assert all(set(s["forms"]) == set(FB.FORMS) for s in entries["sentences"])
    e.extra_lists["read"] = sorted(json.loads((E / "extra.json").read_text())["entries"])
    e.extra_lists["read_sha"] = hashlib.sha256((E / "extra.json").read_bytes()).hexdigest()
    assert e.main("plan", "--output-file", str(E / "plan.json"), "--store-key", f"{D}/inputs/plan.json") == 0
    plan = json.loads((E / "plan.json").read_text())
    assert plan["draws"] == list(FB.DRAWS) and plan["preconditions"]["report_only"] is True and plan["forms"] == list(FB.FORMS)
    capsys.readouterr()

    def read_draw(k, out):
        assert e.main("extra-prefix", "--draw", str(k)) == 0
        folder = capsys.readouterr().out.strip().splitlines()[-1]
        e.inner.put(f"{folder}/index.json", b"{}")
        assert e.main("run-draw", "--draw", str(k), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"), "--extra-cache-key",
                      f"{folder}/index.json", "--extra-cache-sha256", sha, "--output-dir", str(out / f"draw{k}"), "--device", "cpu") == 0

    def finish(k, out):
        assert e.main("control", "--draw", str(k), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"), "--dir",
                      str(out / f"draw{k}"), "--output-file", str(out / f"draw{k}" / "control.json"), "--void-prefix", f"{D}/void") == 0
        assert e.main("upload", "--out-dir", str(out / f"draw{k}"), "--prefix", f"{D}/draws/draw{k}") == 0

    for pod in range(5):
        run = f"20261230T00000{pod}Zp{pod}"
        out = w / run
        out.mkdir()
        assert e.main("preflight", "--declared-sha", DECLARED, "--prefix", D, "--pod", str(pod), "--out-dir", str(out), "--todo-file",
                      str(w / f"todo{pod}")) == 0
        todo = [int(x) for x in (w / f"todo{pod}").read_text().split()]
        assert todo == list(FB.PODS[pod])
        assert e.main("start", "--prefix", D, "--run", run, "--out-dir", str(out)) == 0
        if pod == 1:                                       # the first run reads its first draw, then dies before its control: partial upload
            read_draw(todo[0], out)
            assert e.main("upload", "--partial", "--out-dir", str(out), "--prefix", f"{D}/partial/{run}") == 0
            (w / "log").write_text("x")
            assert e.main("upload-log", "--file", str(w / "log"), "--key", f"{D}/logs/{run}.log") == 0
            run2 = "20261230T010000Zp1"
            out2 = w / run2
            out2.mkdir()
            src = f"partial/{run}/draw{todo[0]}"
            assert e.main("preflight", "--declared-sha", DECLARED, "--prefix", D, "--pod", "1", "--out-dir", str(out2), "--todo-file",
                          str(w / "todo1b"), "--rerun-cause", "pod lost", "--recover", src) == 0
            assert e.main("recover-draw", "--declared-sha", DECLARED, "--preflight-file", str(out2 / "preflight.json"), "--prefix", D,
                          "--from", src, "--draw", str(todo[0]), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"),
                          "--out-dir", str(w / "recover"), "--void-prefix", f"{D}/void") == 0
            todo, out, run = todo[1:], out2, run2
            assert e.main("start", "--prefix", D, "--run", run, "--out-dir", str(out)) == 0
        for k in todo:
            assert e.main("others", "--prefix", D, "--run", run) == 0
            read_draw(k, out)
            finish(k, out)
        (w / "log").write_text("x")
        assert e.main("upload-log", "--file", str(w / "log"), "--key", f"{D}/logs/{run}.log") == 0

    # the reference: smoke, start marker, the declared read, its upload (control last); a second start refuses
    assert e.main("run-reference", "--smoke", "--output-dir", str(w / "smoke-ref"), "--device", "cpu") == 0
    assert e.main("upload", "--out-dir", str(w / "smoke-ref"), "--prefix", f"{D}/smoke/reference-r") == 0
    with pytest.raises(SystemExit, match="start marker"):
        e.main("run-reference", "--declared-sha", DECLARED, "--output-dir", str(w / "ref0"), "--device", "cpu")
    assert e.main("reference-start", "--run", "20261230T020000Z") == 0
    with pytest.raises(SystemExit, match="rerun-cause"):
        e.main("reference-start", "--run", "20261230T020100Z")
    e.env["own"] = env_own
    assert e.main("run-reference", "--declared-sha", DECLARED, "--output-dir", str(w / "ref"), "--device", "cpu") == 0
    assert json.loads((w / "ref" / "control.json").read_text())["reproduced"] is True
    assert e.main("upload", "--out-dir", str(w / "ref"), "--prefix", f"{D}/reference") == 0
    with pytest.raises(SystemExit, match="stands"):
        e.main("reference-start", "--run", "20261230T030000Z", "--rerun-cause", "x")
    # a preflight after the reference still clears (reference/ is a kept folder)
    assert e.main("preflight", "--declared-sha", DECLARED, "--prefix", D, "--pod", "0", "--out-dir", str(w / "late"), "--todo-file",
                  str(w / "late-todo"), "--rerun-cause", "check") == 0 and (w / "late-todo").read_text() == ""

    # the report (CPU), write-once
    v = w / "verdict"
    v.mkdir()
    code = e.main("report", "--declared-sha", DECLARED, "--prefix", D, "--output-file", str(v / "verdict.json"))
    out = json.loads((v / "verdict.json").read_text())
    assert e.main("upload", "--out-dir", str(v), "--prefix", D) == 0
    with pytest.raises(SystemExit, match="write-once"):
        e.main("report", "--declared-sha", DECLARED, "--prefix", D, "--output-file", str(w / "v2.json"))
    TX.check_sampling_refusal(e.sampling, lambda: e.main("plan", "--smoke", "--output-file", str(w / "refused.json")))
    assert MPR.PREFIX.endswith("/meaning-pack-read") and MPR.FORMS == ("R", "R+P", "R+P+C", "R+P+S")          # restored after every step
    return code, out


def test_every_job_step_runs_end_to_end_on_a_local_store(tmp_path, monkeypatch, capsys):
    code, out = run_end_to_end(tmp_path, monkeypatch, capsys)
    assert code == 0 and out["void"] is False and out["kind"] == f"{FB.PROBE}-report" and len(out["draws_read"]) == len(FB.DRAWS), out.get("void_reasons")
    nat = out["strata"]["natural"]
    assert nat["sentences"] == len(NAT_TEXTS) and out["strata"]["fleurs"]["sentences"] == len(FL_TEXTS) and out["adopts"] is None
    assert nat["levels"][FB.REAL]["margin"]["value"] == pytest.approx(.4) and nat["levels"][FB.BLANK]["margin"]["value"] == pytest.approx(0.)
    assert nat["levels"][FB.OFFICIAL]["margin"]["value"] == pytest.approx(.08) and nat["gap_share"][FB.V4]["margin"]["value"] == pytest.approx(.25)
    l_changed = nat["l_changes"]
    assert 0 < l_changed < len(NAT_TEXTS)
    assert nat["differences"][f"{FB.V5} minus {FB.V4}"]["margin"]["difference"] == pytest.approx(.02 * l_changed / len(NAT_TEXTS), abs=1e-6)
    assert out["wrist_drift_ledger"]["file"] == FB.LEDGER_FILE and out["rule"]["draws"] == list(FB.DRAWS)


def test_end_to_end_another_environment_on_the_reference_pod_voids_the_report(tmp_path, monkeypatch, capsys):
    code, out = run_end_to_end(tmp_path, monkeypatch, capsys, env_own=.25)
    assert code == 2 and out["void"] is True and any("another environment" in r for r in out["void_reasons"])


def test_main_refuses_the_meaning_pack_reads_verdict_and_set_commands():
    for cmd in (["verdict", "--prefix", "p", "--declared-sha", "x", "--output-file", "f"], ["sentence-set", "--output-file", "f"]):
        with pytest.raises(SystemExit, match="not a command"):
            FB.main(cmd)


def test_main_refuses_a_changed_lever_before_anything_else(monkeypatch):
    monkeypatch.setitem(LC.FROZEN, "signtranslator/generation/lexical_miss.py", "0" * 64)
    with pytest.raises(SystemExit, match="frozen"):
        FB.main(["exists", "--key", "x"])


def test_inputs_refuse_while_the_real_states_are_unpinned(monkeypatch):
    monkeypatch.setattr(FB, "REFERENCE_STATES_SHA", "PENDING")
    with pytest.raises(SystemExit, match="not pinned"):
        FB.check_reference_manifest([["a", "k", "s", 1]])
    monkeypatch.setattr(FB, "REFERENCE_STATES_SHA", "0" * 64)
    with pytest.raises(SystemExit, match="not the pinned"):
        FB.check_reference_manifest([["a", "k", "s", 1]])


def test_the_state_loader_check_loads_one_state_per_stratum_at_its_frames(local_sets, monkeypatch):
    import evaluate_text_to_motion as E
    loads = []
    monkeypatch.setattr(E, "load_state", lambda store, key, sha: loads.append(key) or types.SimpleNamespace(timestamps=np.arange(50) / 24.))
    recs = FB.load_records(FB.Store(local_sets))
    man = [[r["id"], f"k{i}", "s", 50] for i, r in enumerate(recs)]
    FB.check_state_loader(None, recs, man)
    assert loads == ["k0", f"k{len(NAT_TEXTS)}"]
    man[0][3] = 51
    with pytest.raises(SystemExit, match="recorded frames"):
        FB.check_state_loader(None, recs, man)


def test_the_reference_manifest_refuses_a_refused_or_moved_state(local_sets):
    s = FB.Store(local_sets)
    recs = FB.load_records(s)[:1]
    r = recs[0]
    sk = f"{FB.EXT}/states/{r['group']}/{r['name']}.npz"
    for rep, match in ((dict(status="refused"), "not a converted state"), (dict(status="converted", state_key=sk + "x", state_sha256="s", frames=1),
                                                                            "another state")):
        with pytest.raises(SystemExit, match=match):
            FB.reference_manifest(s, recs, {r["id"]: rep})
    assert FB.reference_manifest(s, recs, {r["id"]: dict(status="converted", state_key=sk, state_sha256="s", frames=7)}) == [[r["id"], sk, "s", 7]]


# ---- the committed dry run, power and rule ------------------------------------------------------------------------------------------

def test_the_committed_dry_run_agrees_with_the_code():
    dry = json.loads((ROOT / "reports/fresh_baseline_dry_run.json").read_text())
    assert dry["reference_states_sha256"] == FB.REFERENCE_STATES_SHA and dry["extraction_done_sha256"] == FB.EXTRACTION_DONE[1]
    assert {s: v["sha256"] for s, v in dry["sets"].items()} == {s: FB.pin_of(s)[1] for s in FB.STRATA}
    assert dry["sets"]["natural"]["records"] == 2000 and dry["sets"]["fleurs"]["records"] == 450 and dry["reference_states"] == 2450
    assert dry["timing_misses"] == 0 and dry["letters_needed"] == [] and dry["stacked_caches_complete"] == len(FB.DRAWS)
    assert dry["timed_caches_pinned"] == len(FB.DRAWS) and dry["cost"] == FB.cost(dry) and dry["base"]["rc0"] == "rc0-candidate-v5"
    assert dry["maps"]["same_text_pairs"] == 0 and dry["srt_check"]["clips"] == 2000
    assert len(dry["natural"]["structure"]["clusters"]) == 2000 and max(dry["natural"]["structure"]["clusters"]) + 1 == dry["sets"]["natural"]["clusters"]
    text = json.dumps(dry)
    assert '"text"' not in text and "caption" not in text.replace("caption_matches", "")     # counts only: no caption


def test_the_committed_power_agrees_with_the_dry_run():
    power = json.loads((ROOT / "reports/fresh_baseline_power.json").read_text())
    assert power["kind"] == f"{FB.PROBE}-power" and power["lc"]["draws"] == 32
    assert {r["draws"] for k, r in power["results"].items() if not k.startswith("bleu")} == set(FB.POWER_DRAWS)
    assert all(r["sentences"] == 2000 for k, r in power["results"].items() if not k.startswith("bleu"))
    assert power["busiest_pod_draws"]["16"] == max(len(v) for v in FB.PODS.values()) == 4 and power["busiest_pod_draws"]["32"] == 7
    comp = power["bleu_draw_component"]
    assert comp["8"] > comp["16"] > comp["32"] and power["lc"]["changed_sentences"] == 944
    dm = json.loads((ROOT / "reports/fresh_baseline_dry_run.json").read_text())
    assert all(r["changed"] == dm["natural"]["l_changes"] for k, r in power["results"].items() if not k.startswith("bleu"))
    # the rule's choice of 16 draws: 32 would put 7 draws on one pod beyond the 30-hour budget at the dry run's slowest read
    assert 7 * dm["cost"]["hours_per_draw"][1] > 30 > 4 * dm["cost"]["hours_per_draw"][1] + FB.SMOKE_HOURS


def test_the_rule_is_a_draft_and_names_its_constants(tmp_path):
    text = FB.RULE.read_text()
    assert "DRAFT" in text.upper()[:4000]
    with pytest.raises(SystemExit):
        FB.check_declared(hashlib.sha256(FB.RULE.read_bytes()).hexdigest())             # a draft is never declared
    for value in (FB.SETS["natural"][1], FB.SETS["fleurs"][1], FB.REFERENCE_STATES_SHA, FB.EXTRACTION_DONE[1], "adopts nothing", "201–216",
                  "10,000", "2.5%", "224", "seen host", "dailymoth-70h-full", "$6/h", "report only", FB.LC_VERDICT[1][:8], "ENV_CHECK", "64"):
        assert value in text, value


# ---- the job ------------------------------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_order():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ('EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}', "smoke-check --output-file", 'cache 201 "$D/smoke/cache-$RUN"', '--void-prefix "$D/void"',
                   'FB_CACHE_ONLY', '--store-key "$D/inputs/plan.json"', 'run start --prefix "$D" --run "$RUN"', 'run others --prefix "$D"',
                   '"$D/partial/$RUN"', '--store-key "$D/inputs/entries.json"', 'FRESH-BASELINE-DONE', '> "$W/quiet/$name.log" 2>&1',
                   'BUDGET_SECONDS=${BUDGET_SECONDS:-108000}', 'case "$POD" in 0|1|2|3|4)', 'D=$O/round20/fresh-baseline-read',
                   'T=scripts/fresh_baseline_read.py', '--comp-a-job-file runpod/fleet/fresh_baseline.sh', 'run-reference --smoke',
                   'reference-start --run', 'upload --out-dir "$W/reference" --prefix "$D/reference"', 'report --declared-sha'):
        assert needle in job, needle
    for gone in ("LC_", "LEXICAL-MISS", "lexical_miss_confirm", "verdict --declared-sha", "--upload-set"):
        assert gone not in job, gone
    smoke = job.index('run_in "$CHECK_TIMEOUT" smoke-check --output-file "$SMOKE_OUT')
    declared = job.index('[ -n "${FB_DECLARED:-}" ] || { alert "FB_DECLARED is not set: no declared read without the declared rule\'s SHA-256"; done_ 1; }\nE=')
    assert smoke < declared < job.index("run preflight") < job.index('--store-key "$D/inputs/plan.json"') < job.index("run start")
    ref = job.index('if [ "$PHASE" = reference ]')
    assert ref < job.index("run-reference --smoke") < job.index("run reference-start") < job.index('run-reference --declared-sha') < smoke
    assert job.index("FB_CACHE_ONLY:-0") < job.index('--store-key "$D/inputs/plan.json"')


def test_the_draw_part_of_the_job_is_the_l_confirm_jobs():
    def body(s, start, end):
        part = s[s.index(start):s.index(end)] if end else s[s.index(start):]
        return [ln.strip() for ln in part.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    lc = (ROOT / LC.JOB_FILE).read_text()
    fb = JOB.read_text()
    swap = lambda ln: (ln.replace("LC_", "FB_").replace("lexical-miss-confirm", "fresh-baseline-read").replace("lexical_miss_confirm.sh", "fresh_baseline.sh")   # noqa: E731
                       .replace("lexical_miss_confirm_read.py", "fresh_baseline_read.py").replace("gates, the stored entry lists", "timing, the stored entry lists")
                       .replace("the verdict is written void", "the report is written void"))
    assert body(fb, "cache() {", "# ---- smoke:") == [swap(x) for x in body(lc, "cache() {", "# ---- smoke:")]
    assert body(fb, "# ---- the declared read", None) == [swap(x) for x in body(lc, "# ---- the declared read", None)]


# ---- mutants ---------------------------------------------------------------------------------------------------------------------

def module_from(source: str):
    mod = types.ModuleType("fresh_baseline_read_mutant")
    mod.__file__ = str(ROOT / "scripts/fresh_baseline_read.py")
    exec(compile(source, "fresh_baseline_read_mutant", "exec"), mod.__dict__)
    return mod


_SYNTH = {}


def battery(mod) -> bool:
    """What every mutant must break: the store, the forms, the maps, the reference control and the report's arithmetic."""
    try:
        names = frozenset({TEST_NAME})
        assert not mod.allowed(FB.MIRROR_PREFIX + "raw/raw_videos.tar.gz", names) and not mod.allowed(FB.DEV_SET_KEY, names)
        assert not mod.allowed(f"{FB.EXT}/states/dm70/{TEST_NAME[1]}.json", names) and not mod.allowed(f"{FB.EXT}/reports/dm70/{TEST_NAME[1]}.npz", names)
        assert not mod.allowed(f"{FB.EXT}/states/dm70/{DEV_NAME[1]}.npz", names) and mod.allowed(f"{FB.EXT}/states/dm70/{TEST_NAME[1]}.npz", names)
        assert not mod.allowed(f"{FB.R20}/lexical-miss-confirm/caches/draw201/index.json", names) and not mod.allowed(M.C20[0], names)
        assert not mod.allowed(F.DM70_TRAIN_TSV["srt_data"], names) and not mod.allowed(f"{FB.EXT}/landmarks/dm70/{TEST_NAME[1]}.npz", names)
        s = dict(forms={FB.V4: form(["go"]), FB.V5: form(["go"]), FB.OFFICIAL: form(["go"])})
        assert [mod.copy_source(s, f) for f in FB.FORMS] == [None, FB.V4, None]
        rec = mod.timing_record("She said we will go home.", RES, BUNDLE, "tstar")
        assert mod.check_timing(rec) == [] and rec["forms"][FB.OFFICIAL]["frames"] == rec["official"]["frames"]
        bad = dict(rec, forms=dict(rec["forms"], **{FB.OFFICIAL: dict(rec["forms"][FB.OFFICIAL], frames=rec["official"]["frames"] + 1)}))
        assert mod.check_timing(bad)
        kinds, texts = ["fleurs"] * 9, ["a", "a", "a", "b", "b", "b", "c", "d", "e"]
        for seed in range(20):
            perm, nxt = mod.text_maps(kinds, seed, texts=texts)
            assert all(texts[perm[i]] != texts[i] and texts[nxt[i]] != texts[i] and perm[i] != i for i in range(9)) and sorted(perm) == list(range(9))
        texts = ["d", "f", "b", "d"]
        perm, _ = mod.text_maps(["fleurs"] * 4, 0, texts=texts)
        assert all(texts[perm[i]] != texts[i] and perm[i] != i for i in range(4))
        recs = [dict(id=f"r{i}") for i in range(2)]
        man = [[f"r{i}", "k", "s", 120] for i in range(2)]
        assert mod.reference_control(dict(rows=[ref_row(0), ref_row(1)]), recs, man, smoke=False) == []
        assert mod.reference_control(dict(rows=[ref_row(0), ref_row(1, blank_own=.3)]), recs, man, smoke=False)
        assert mod.reference_control(dict(rows=[ref_row(0, frames=121), ref_row(1)]), recs, man, smoke=False)
        if "synth" not in _SYNTH:
            _SYNTH["synth"] = synth(n_nat=8, n_fl=4)
            _SYNTH["env"] = synth(n_nat=8, n_fl=4, env=.3)
            _SYNTH["ctl"] = dict(_SYNTH["synth"], ref_control=dict(_SYNTH["synth"]["ref_control"], reproduced=False))
        sy = _SYNTH["synth"]
        sizes = {"natural": 8, "fleurs": 4}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "SETS", {k: (v[0], v[1], sizes[k]) for k, v in FB.SETS.items()})
            mp.setattr(mod, "code_digest", FB.code_digest)
            with mod.bound():
                o = mod.report(dict(_sha256="P"), sy["shards"], sy["controls"], sy["records"], sy["reference"], sy["ref_control"],
                               declared="D" * 64, entries=dict(_sha256="E"), units=sy["units"], boot=200)
                v = mod.report(dict(_sha256="P"), _SYNTH["env"]["shards"], _SYNTH["env"]["controls"], _SYNTH["env"]["records"],
                               _SYNTH["env"]["reference"], _SYNTH["env"]["ref_control"], declared="D" * 64, entries=dict(_sha256="E"),
                               units=_SYNTH["env"]["units"], boot=200)
                c = _SYNTH["ctl"]
                vc = mod.report(dict(_sha256="P"), c["shards"], c["controls"], c["records"], c["reference"], c["ref_control"], declared="D" * 64,
                                entries=dict(_sha256="E"), units=c["units"], boot=200)
        assert v["void"] is True and vc["void"] is True and o["void"] is False and o["report_only"] is True and "adopted" not in o
        nat = o["strata"]["natural"]
        assert nat["levels"][FB.REAL]["margin"]["value"] == pytest.approx(.31) and nat["levels"][FB.BLANK]["margin"]["value"] == pytest.approx(0.)
        assert o["strata"]["l_changes"]["levels"][FB.REAL]["margin"]["value"] == pytest.approx(.32)
        d = o["strata"]["l_changes"]["differences"][f"{FB.V5} minus {FB.V4}"]["margin"]
        assert d["difference"] == pytest.approx(.04, abs=1e-9)
        idx = [i for i, r in enumerate(sy["records"]) if r["stratum"] == "natural"]
        rs = M.resamples(len(FB.DRAWS), [sy["records"][i]["video"] for i in idx], 200)
        tw = M.twoway(FB.matrix(sy["shards"], sy["reference"], FB.V5, "margin", idx), rs, level=FB.ALPHA)
        assert nat["levels"][FB.V5]["margin"]["lower_adjusted"] == tw["lower_adjusted"]
        g = nat["gap_share"][FB.V4]["margin"]["value"]
        assert g == pytest.approx(nat["levels"][FB.V4]["margin"]["value"] / .31, abs=1e-4)
        assert nat["differences"][f"{FB.REAL} minus {FB.BLANK}"]["margin"]["t"]["se"] == 0.
        assert set(o["strata"]) == {"natural", "complete_sentence", "fleurs", "l_changes"} and o["strata"]["complete_sentence"]["sentences"] == 4
        assert nat["wrist_guard"][f"{FB.V5} against {FB.V4}"]["readings"]["raw"]["left"]["margin"] == FB.WRIST_MARGIN["left"]
        return True
    except (AssertionError, ValueError, KeyError, TypeError, SystemExit, IndexError, ZeroDivisionError):
        return False


MUTANTS = [
    ("    if key.startswith(MIRROR_PREFIX) or any(w in low for w in F._REFUSED_WORDS):", "    if any(w in low for w in F._REFUSED_WORDS):"),
    ("            return (m.group(2), m.group(3)) in names", "            return True"),
    ("        return mode == \"dry-run\" and key in DRY_RUN_KEYS", "        return True"),
    ("        return key == LC_VERDICT[0]", "        return True"),
    ("    if key in (M.C20[0], G.RATER_EXPORT[0]) or key.startswith(f\"{R20}/rater-read-1/\"):\n        return False\n", ""),
    ("        if m and names is not None and (m.group(1), m.group(4)) in ((\"states\", \"npz\"), (\"reports\", \"json\")):",
     "        if m and names is not None:"),
    ("        if key in {k for k, _, _ in SETS.values()} or key == EXTRACTION_DONE[0]:\n            return True\n        m = _STATE_KEY.match(key)",
     "        if True:\n            return True\n        m = _STATE_KEY.match(key)"),
    ("    if form in (V4, OFFICIAL):\n        return None", "    if form == V4:\n        return None"),
    ("                           n=off[\"n\"], w=off[\"w\"], frames=off[\"frames\"], vt_frames=off[\"frames\"])",
     "                           n=off[\"n\"], w=off[\"w\"], frames=rec[\"forms\"][V4][\"frames\"], vt_frames=off[\"frames\"])"),
    ("    if o[\"frames\"] != off[\"frames\"] or o[\"vt_frames\"] != off[\"frames\"]:", "    if False:"),
    ("            if keys[perm[i]] == keys[i]:", "            if False:"),
    ("            nxt[i] = next(idx[(j + d) % len(idx)] for d in range(1, len(idx) + 1) if keys[idx[(j + d) % len(idx)]] != keys[i])",
     "            nxt[i] = idx[(j + 1) % len(idx)]"),
    ("                    if keys[pa] != keys[i] and pa != i and keys[pi] != keys[a] and pi != a:", "                    if keys[pa] != keys[i]:"),
    ("        if not smoke and row[REAL].get(\"frames\") != manifest[i][3]:", "        if False:"),
    ("        if abs(row[BLANK][\"own\"] - row[REAL][\"blank_own\"]) > LIKELIHOOD_TOLERANCE or abs(row[BLANK][\"blank_own\"] - row[REAL][\"blank_own\"]) > LIKELIHOOD_TOLERANCE:",
     "        if False:"),
    ("            if abs(row[\"env\"][\"own\"] - d[\"forms\"][OFFICIAL][\"blank_own\"]) > LIKELIHOOD_TOLERANCE:", "            if False:"),
    ("    if control.get(\"reproduced\") is not True:", "    if False:"),
    ("        return None if x.get(\"own\") is None or x.get(\"blank_own\") is None else x[\"own\"] - x[\"blank_own\"]",
     "        return None if x.get(\"own\") is None else x[\"own\"]"),
    ("    if form in REFERENCE_FORMS:\n        return reference[\"rows\"][i][form]", "    if form in REFERENCE_FORMS:\n        return reference[\"rows\"][(i + 1) % len(reference[\"rows\"])][form]"),
    ("    rs = M.resamples(len(DRAWS), [records[i][\"video\"] for i in idx], boot)\n    rows0",
     "    rs = M.resamples(len(DRAWS), [records[i][\"id\"] for i in idx], boot)\n    rows0"),
    ("    return np.take_along_axis(per, draws.T, axis=0).mean(0)", "    return per.mean(0)"),
    ("                lower_adjusted=round(float(np.percentile(means, 100 * ALPHA)), digits), se=round(float(means.std(ddof=1)), digits))",
     "                lower_adjusted=round(float(np.percentile(means, 5)), digits), se=round(float(means.std(ddof=1)), digits))"),
    ("                      margin=share(marg[f][0], marg[f][1], marg[REAL][0], marg[REAL][1]))",
     "                      margin=share(marg[f][0], marg[f][1], marg[REAL][0] + .1, marg[REAL][1] + .1))"),
    ("               complete_sentence=[i for i, r in enumerate(records) if r[\"stratum\"] == \"natural\" and r.get(\"complete_sentence\")],",
     "               complete_sentence=[i for i, r in enumerate(records) if r[\"stratum\"] == \"natural\"],"),
    ("    void = MPR.void_reasons(plan, {k: shards[k] for k in present}, controls, records) + reference_void(reference, ref_control, shards, records,",
     "    void = MPR.void_reasons(plan, {k: shards[k] for k in present}, controls, records) + 0 * reference_void(reference, ref_control, shards, records,"),
    ("            delta = round(MARGIN_FRACTION * (span[1] - span[0]), 5)", "            delta = round(.05 * (span[1] - span[0]), 5)"),
    ("    return dict(out, void=False, strata=strata,", "    return dict(out, void=False, adopted=True, strata=strata,"),
]


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))
