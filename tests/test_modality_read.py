"""The modality read (scripts/modality_read.py, runpod/fleet/modality_read.sh, reports/modality_read_rule.md, a DRAFT): the rule gate, the
store's hygiene (every excluded set refused or excluded), the arms (they differ only inside modal spans), the set's draw, the two caches of a
draw, the per-draw control, the primary's non-inferiority and every guard, void and refusals, first read stands, the upload order, mutants of
the decision and hygiene code, and the job. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import modality_read as X  # noqa: E402
import stacked_read as S  # noqa: E402
import vocab_gate as G  # noqa: E402

JOB = ROOT / "runpod/fleet/modality_read.sh"
SOURCE = (ROOT / "scripts/modality_read.py").read_text()
DECLARED = "a" * 64
PLACE = dict(gpu="NVIDIA L40S", python="3.12")
VOCAB = {w: 1. for w in ("future", "must", "maybe", "go", "home", "house", "not", "should", "cook", "rice", "store", "eat", "big", "dog")}
V1 = dict(fix_targets=["future", "maybe", "not", "should"], admitted={})
UNION = dict(fix_targets=["future", "maybe", "must", "not", "should"])
OPTIONS = X.arm_options(V1, UNION)


# ---- the rule and the constants ---------------------------------------------------------------------------------------------------

def test_the_committed_rule_is_a_draft_or_declared_and_a_read_checks_it(tmp_path):
    text = X.RULE.read_text()
    head = text[:4000]
    sha = hashlib.sha256(text.encode()).hexdigest()
    if "not yet declared" in head:
        assert "DRAFT" in head and X.declared_time() is None
        with pytest.raises(SystemExit):
            X.check_declared(sha)
    else:
        assert "draft" not in head.lower() and X.declared_time() is not None and X.check_declared(sha) == sha
    with pytest.raises(SystemExit, match="MR_DECLARED"):
        X.check_declared(None)
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n**Declared 2026-12-24 03:00 UTC**\n")
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha and X.declared_time(rule) == "2026-12-24 03:00 UTC"


def test_the_rule_names_its_figures_and_pins():
    text = X.RULE.read_text()
    for figure in (X.SET_SHA, "−0.015 nats", "−0.50", "−0.02", "10,000", "201–232", "600", "e7e1559b", "6a1dcc80", "cbbde609", "d607ff8d",
                   "1ddc043a", "ffc1449c", "c8f9ba9d", "24ac16f2", "99508be6", "f2571d8d", "ca562273", "$1.09", "2,783", "23,933", "0.8837",
                   "independent review", "−0.03 nats", "403 videos", "0.116", "no detectable harm on v1", "d316d544", "fecec2d0",
                   "NMM layer on", "All pass (joint)", "Spend risk", "$87", "66 h per pod", "A+M against A+R", "MAYBE in both"):
        assert figure in text, figure
    assert (X.NI_MARGIN, X.SPECIFIC_MARGIN, X.BLEU_MARGIN, X.SPOT_FLOOR, X.ALPHA, X.BOOT, X.CUM_MARGIN) == (.015, .015, .5, -.02, .025, 10000, .03)
    assert X.FORMS == ("O", "A", "A+M", "A+R") and X.ARMS == ("A", "A+M")
    assert (X.SET_SENTENCES, X.PER_VIDEO, X.MIN_TOKENS, X.MAX_TOKENS) == (600, 2, 3, 40)


def test_draws_are_the_stacked_reads_and_the_two_pods_partition_them():
    assert X.DRAWS == S.DRAWS and sorted(sum(map(list, X.PODS.values()), [])) == list(X.DRAWS)
    assert len(X.PODS) == 2 and all(len(d) == 16 for d in X.PODS.values()) and X.SMOKE_DRAW in X.DRAWS


def test_the_pins_are_the_candidate_the_gates_and_the_stacked_reads():
    import rc_translate as RC
    import vocab_gate_v2 as G2
    assert X.CANDIDATE_SHA256 == RC.CANDIDATE_CONFIG_SHA256
    c = X.candidate()
    assert c["finger_filter"]["hz"] == 5.0 and c["finger_filter"]["order"] == 4
    assert X.GATE_V1 == G2.V1_GATE and X.GATE_V2[0] == G2.GATE_KEY and X.STACKED_SET == (S.SET_KEY, S.SET_SHA)
    assert X.STACKED_ENTRIES[0] == f"{S.PREFIX}/inputs/entries.json" and X.PREFIX.endswith("round20/modality-read")


def test_an_edited_candidate_is_refused(tmp_path):
    c = json.loads((ROOT / X.CANDIDATE_FILE).read_bytes())
    c["finger_filter"]["hz"] = 4.0
    p = tmp_path / "c.json"
    p.write_text(json.dumps(c))
    with pytest.raises(SystemExit, match="pinned candidate_v1"):
        X.candidate(p)


# ---- hygiene: what the read may open ---------------------------------------------------------------------------------------------

R20 = X.R20


@pytest.mark.parametrize("key", [
    f"{R20}/stacked-read/verdict.json", f"{R20}/stacked-read/draws/draw201/run-draw201.json", f"{R20}/stacked-read/consensus/group1.json",
    f"{R20}/stacked-read/logs/x.log", f"{R20}/stacked-read/partial/r/draw201/run-draw201.json", f"{R20}/stacked-read/smoke/r/plan.json",
    f"{R20}/stacked-read/caches/draw233/index.json", f"{R20}/stacked-read/caches/draw199/index.json", f"{R20}/stacked-read/caches/draw201/shard-0-of-4.json",
    f"{R20}/reserve.json", f"{R20}/phase-b/reserve-sentences.json", "acquisition/x/reserve/y.json", f"{R20}/phase-b/verdict.json",
    f"{R20}/w5-variants/w5-verdict.json", f"{R20}/levers23-w5/verdict.json", f"{R20}/vocab-gate/runs/r/shards/run-shard-0.json",
    "acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/devtest_1000_0.MOV",
])
def test_the_store_refuses_every_outcome_and_held_back_key(key):
    assert not X.allowed(key)


@pytest.mark.parametrize("key", [
    f"{R20}/stacked-read/caches/draw201/index.json", f"{R20}/stacked-read/caches/draw232/states/ab-s3.npz", X.STACKED_ENTRIES[0], S.SET_KEY,
    X.GATE_V1[0], X.GATE_V2[0], G.D20[0], X.C20[0], G.RATER_EXPORT[0], f"{X.PREFIX}/draws/draw201/control.json", X.FLORES_DEVTEST[0],
    G.R10[0], X.OPENASL[0], "training-runs/sign-recognizer-v2/run.json", S.A10_SHARD[0], S.A10_CACHE[0],
])
def test_the_store_allows_the_reads_inputs(key):
    assert X.allowed(key)


def test_the_guarded_store_refuses_reads_and_writes_outside(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    inner.put(f"{R20}/stacked-read/verdict.json", b"{}")
    store = X.Store(inner)
    for fn in (lambda: store.get(f"{R20}/stacked-read/verdict.json"), lambda: store.exists(f"{R20}/stacked-read/verdict.json"),
               lambda: store.list(f"{R20}/stacked-read/draws/"), lambda: store.put(f"{R20}/stacked-read/x.json", b"{}"),
               lambda: store.put(G.GATE_KEY, b"{}")):
        with pytest.raises(SystemExit):
            fn()
    store.put(f"{X.PREFIX}/inputs/x.json", b"1")
    assert store.get(f"{X.PREFIX}/inputs/x.json") == b"1"


# ---- the arms differ only inside modal spans ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,a,m", [
    ("I will go home.", ["go", "home"], ["future", "go", "home"]),
    ("It might rain at home.", ["home"], ["maybe", "home"]),
    ("I'm going to cook rice.", ["go", "cook", "rice"], ["future", "cook", "rice"]),
    ("You mustn't eat.", ["not", "eat"], ["must", "not", "eat"]),
])
def test_a_modal_sentence_differs_only_inside_its_modal_span(text, a, m):
    r = X.arm_record(text, VOCAB, OPTIONS)
    assert r["arms"]["A"]["words"] == a and r["arms"]["A+M"]["words"] == m
    assert r["changed"] and set(r["changed"]) <= set(r["modal"]) and X.by_modality(r)


@pytest.mark.parametrize("text", ["The house is big.", "I would go home.", "You must cook rice.", "The dog eats rice at the store."])
def test_a_sentence_without_a_mapped_modal_is_identical_in_both_arms(text):
    r = X.arm_record(text, VOCAB, OPTIONS)
    assert r["arms"]["A"] == r["arms"]["A+M"] and not r["changed"] and not X.by_modality(r)


def test_changed_tokens_name_every_token_of_a_differing_row():
    a = [dict(tokens=["i"], entry=None, kind="stop"), dict(tokens=["will"], entry=None, kind="stop"), dict(tokens=["go"], entry="go", kind="exact")]
    m = [dict(tokens=["i"], entry=None, kind="stop"), dict(tokens=["will"], entry="future", kind="exact"), dict(tokens=["go"], entry="go", kind="exact")]
    assert X.changed_tokens(a, m) == {1} and X.changed_tokens(a, a) == set()
    m2 = [dict(tokens=["i"], entry=None, kind="stop"), dict(tokens=["will"], entry=None, kind="stop"), dict(tokens=["go"], entry="walk", kind="exact")]
    rec = dict(differ=True, changed=sorted(X.changed_tokens(a, m2)), modal=[1])
    assert not X.by_modality(rec)                                    # a change outside the modal span: not modality alone
    assert not X.by_modality(dict(differ=True, changed=[1], modal=None))


# ---- the fresh set: every excluded set, the per-video cap ----------------------------------------------------------------------------

def oasl(vid, yid, text, split="train"):
    return {"vid": vid, "yid": yid, "raw-text": text, "split": split}


def test_eligibility_excludes_every_named_set_and_counts_each():
    from round20_lib import text_key
    names = list(X.EXCLUDED)
    assert {"r10", "r14b", "r19", "stem", "g4", "flores-dev", "flores-devtest", "d20", "c20", "rater-draw", "stacked-set"} == set(names)
    texts = {n: {text_key(f"Will the {n} go home?")} for n in names}
    rows = [oasl(f"v{i}", f"y{i}", f"Will the {n} go home?") for i, n in enumerate(names)]
    rows += [oasl("vy", "YT", "I will go home now."), oasl("va", "ya", "I will go home."), oasl("vb", "yb", "i WILL go home"),
             oasl("vc", "yc", "The house is big."), oasl("vd", "yd", "I would go home."), oasl("ve", "ye", "Go."),
             oasl("vf", "yf", " ".join(["home"] * 41) + " will go")]
    out, counts = X.eligible(rows, texts, {"YT"}, VOCAB, OPTIONS)
    assert [r["vid"] for r in out] == ["va"]
    assert counts["by_source"] == {n: 1 for n in names} and counts["excluded_text"] == len(names)
    assert (counts["video_excluded"], counts["duplicate"], counts["length"], counts["pool"], counts["arms_differ"]) == (1, 1, 2, 3, 1)
    assert counts["modal_item_unchanged"] == 1 and counts["no_modal_item"] == 1 and counts["unchanged_share"] == round(1 - 1 / 3, 4)


def test_the_set_is_hashed_order_capped_per_video_and_refuses_when_short():
    rows = [dict(oasl(f"v{i}", f"y{i % 3}", "t"), record={}) for i in range(30)]
    out = X.draw_set(rows, n=6, per_video=2)
    assert len(out) == 6 and all(sum(r["yid"] == y for r in out) == 2 for y in ("y0", "y1", "y2"))
    order = sorted(rows, key=lambda r: hashlib.sha256(f"{X.SET_SALT}|{r['vid']}".encode()).hexdigest())
    assert out[0] == order[0]
    with pytest.raises(SystemExit, match="per-video cap"):
        X.draw_set(rows, n=7, per_video=2)


def test_exclusion_texts_come_from_every_text_field_and_csv():
    raw = json.dumps(dict(records=[dict(text="Hello, World!", source=dict(text="Nested \"one\"")), dict(text="")],
                          video=dict(video_id="abcDEF12345"))).encode()
    assert X.json_texts(raw) == {"hello world", 'nested one'} and X.video_ids(raw) == {"abcDEF12345"}
    assert X.csv_texts(b"id,sentence,domain\n1,A cat.,wikinews\n") == {"a cat"}


def test_an_empty_exclusion_source_refuses(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    pins = {}
    ids = b"YT1 YT2"
    inner.put(X.YOUTUBE_ASL_IDS[0], ids)
    for name, (pin, kind) in X.EXCLUDED.items():
        body = b"id,sentence,domain\n1,x y,d\n" if kind == "csv" else json.dumps(dict(records=[dict(text=f"{name} text")])).encode()
        inner.put(pin[0], body)
        pins[name] = ((pin[0], hashlib.sha256(body).hexdigest()), kind)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "YOUTUBE_ASL_IDS", (X.YOUTUBE_ASL_IDS[0], hashlib.sha256(ids).hexdigest()))
        mp.setattr(X, "EXCLUDED", pins)
        texts, videos = X.exclusions(X.Store(inner))
        assert texts["d20"] == {"d20 text"} and videos == {"YT1", "YT2"}
        empty = json.dumps(dict(records=[])).encode()
        inner.put(pins["c20"][0][0], empty)
        mp.setattr(X, "EXCLUDED", dict(pins, c20=((pins["c20"][0][0], hashlib.sha256(empty).hexdigest()), "json")))
        with pytest.raises(SystemExit, match="exclusion would be empty"):
            X.exclusions(X.Store(inner))
        mp.setattr(X, "EXCLUDED", dict(pins, c20=((pins["c20"][0][0], "0" * 64), "json")))
        with pytest.raises(SystemExit, match="not the pinned"):
            X.exclusions(X.Store(inner))


# ---- the entries and the two caches ------------------------------------------------------------------------------------------

def test_entries_list_both_arms_and_the_extra_only_what_the_stacked_caches_lack():
    res = dict(r10=VOCAB, vocab=VOCAB, options=OPTIONS)
    records = [dict(id="s1", text="I will go home."), dict(id="s2", text="It might rain at home.")]
    payload, extra = X.entries_payload(records, res, {"go": 1., "home": 1.}, smoke=True)
    assert payload["entries"] == {"future": 1., "go": 1., "home": 1., "maybe": 1.} and extra == dict(entries={"future": 1., "maybe": 1.})
    assert [s["id"] for s in payload["sentences"]] == ["s1", "s2"] and payload["sentences"][0]["arms"]["A+M"]["words"] == ["future", "go", "home"]
    with pytest.raises(SystemExit, match="other seconds"):
        X.entries_payload(records, res, {"go": 2.}, smoke=True)
    with pytest.raises(SystemExit, match="do not differ"):
        X.entries_payload([dict(id="s3", text="The house is big.")], res, {}, smoke=True)


def cache(entries, draw=201, samples=16, **kw):
    settings = dict(mix_key=G.R10[0], mix_sha256=G.R10[1], checkpoint_key=G.W14B[0], generator_mix_sha256=G.R14B[1],
                    recognizer_run="sign-recognizer-v3d", guidance=1.5, part_temperature=dict(body=1.1), draw=draw, samples=samples)
    settings.update(kw)
    return dict(settings=settings, entries=[dict(entry=e) for e in entries])


def test_a_draws_two_caches_must_share_the_official_recipe_and_split_the_entries():
    base, extra = cache(["go", "home"]), cache(["future"])
    assert X.cache_misses(base, extra, 201, ["go", "home", "future"]) == []
    assert X.cache_misses(base, cache(["future"], samples=4), 201, ["future"], smoke=True) == []
    for bad, needed in ((cache(["future"], draw=202), ["future"]), (cache(["future"], guidance=2.), ["future"]),
                        (cache(["future"], no_decoder_gains=True), ["future"]), (cache(["go"]), ["go"]), (cache(["future"], samples=8), ["future"]),
                        (cache(["future"]), ["future", "maybe"])):
        assert X.cache_misses(base, bad, 201, needed), bad
    assert X.cache_misses(cache(["go"], recognizer_run="sign-recognizer-v2"), cache(["future"], recognizer_run="sign-recognizer-v2"), 201, ["go"])


# ---- the control ---------------------------------------------------------------------------------------------------------------

def entries_for(records):
    res = dict(r10=VOCAB, vocab=VOCAB, options=OPTIONS)
    payload, _ = X.entries_payload(records, res, {}, smoke=False)
    return dict(payload, _sha256="E")


RECORDS = [dict(id=f"s{i}", text=t, video=f"y{i // 2}") for i, t in enumerate(["I will go home.", "It might rain at home.", "I'm going to cook rice.",
                                                              "You mustn't eat.", "Will you go home?", "We will eat rice at home."] * 5)]
S_N = len(RECORDS)


def plan_for():
    return dict(kind="modality-read-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"], finger=[5.0, 4], arms=list(X.ARMS),
                stacked_caches={str(k): f"{k:064d}"[-64:] for k in X.DRAWS}, draws=list(X.DRAWS), _sha256="P")


def shard_for(k, entries, plan, **kw):
    rows = []
    for s in entries["sentences"]:
        rows.append(dict(id=s["id"], forms={a: dict(own=.3, deranged=.2, blank_own=.2, frames=100, words=s["arms"][a]["words"]) for a in X.FORMS}))
    c = cache([], draw=k)["settings"]
    out = dict(plan_sha256="P", entries_sha256="E", arms=list(X.FORMS), draw=k, set_sha256=X.SET_SHA, rows=rows,
               caches=dict(stacked=dict(draw=k, samples=16, recipe=c, sha256=plan["stacked_caches"][str(k)]),
                           extra=dict(draw=k, samples=16, recipe=c, sha256="x")))
    out.update(kw)
    return out


def test_the_control_checks_structure_only():
    plan, entries = plan_for(), entries_for(RECORDS[:6])
    good = shard_for(201, entries, plan)
    assert X.control_rows(good, plan, entries, draw=201) == []
    bad = json.loads(json.dumps(good))
    bad["rows"][0]["forms"]["A+M"]["words"] = ["go", "home"]
    assert any("other words" in m for m in X.control_rows(bad, plan, entries, draw=201))
    bad = json.loads(json.dumps(good))
    bad["rows"][1]["forms"]["A+M"]["frames"] = 101
    assert any("one predicted length" in m for m in X.control_rows(bad, plan, entries, draw=201))
    bad = json.loads(json.dumps(good))
    bad["rows"][2]["forms"]["A"]["blank_own"] = None
    assert any("likelihood" in m for m in X.control_rows(bad, plan, entries, draw=201))
    bad = json.loads(json.dumps(good))
    bad["caches"]["extra"]["draw"] = 202
    assert any("extra cache" in m for m in X.control_rows(bad, plan, entries, draw=201))
    bad = json.loads(json.dumps(good))
    bad["caches"]["stacked"]["sha256"] = "0" * 64
    assert any("plan's" in m for m in X.control_rows(bad, plan, entries, draw=201))
    bad = json.loads(json.dumps(good))
    bad["rows"] = bad["rows"][::-1]
    assert any("in order" in m for m in X.control_rows(bad, plan, entries, draw=201))
    e2 = json.loads(json.dumps(entries))
    e2["sentences"][0]["changed"] = [0, 1]                            # a difference outside the modal span
    assert any("modality alone" in m for m in X.control_rows(good, plan, dict(e2, _sha256="E"), draw=201))
    assert X.control_rows(dict(good, set_sha256="other"), plan, entries, draw=201)
    assert X.control_rows(good, plan, entries, draw=233)
    bad = json.loads(json.dumps(good))
    bad["rows"][3]["forms"]["O"]["frames"] = 101
    assert any("one predicted length" in m for m in X.control_rows(bad, plan, entries, draw=201))
    for change in (lambda s: s["sham"].clear(), lambda s: s["arms"]["A+R"]["words"].__setitem__(0, "zzz"),
                   lambda s: s["arms"]["A+R"]["words"].__setitem__(s["sham"][0][0], "future")):
        e3 = json.loads(json.dumps(entries))
        change(e3["sentences"][0])
        sh = json.loads(json.dumps(good))
        sh["rows"][0]["forms"]["A+R"]["words"] = e3["sentences"][0]["arms"]["A+R"]["words"]
        assert any("sham" in m for m in X.control_rows(sh, plan, dict(e3, _sha256="E"), draw=201))


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def draws(delta=0., spot=0., spec=0., bleu_bad=False, wrist=1., base_wrist=1.2, blank_extra=0., seed=0, alternate=None, levers=0., sham=-.05,
          frames_at=None):
    """{draw: shard}: A+M shifted by ``delta`` over A, A by ``levers`` over the official form O, the sham A+R by ``sham`` over A."""
    rng = np.random.default_rng(seed)
    out = {}
    for j, k in enumerate(X.DRAWS):
        rows = []
        dk = rng.normal() * .004
        shift = delta if alternate is None else alternate[j % 2]
        for i, r in enumerate(RECORDS):
            base_own = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            fr = {}
            for a in X.FORMS:
                m = a == "A+M"
                own = base_own + (shift + rng.normal() * .002 if m else -levers if a == "O" else sham + rng.normal() * .002 if a == "A+R" else 0.)
                fr[a] = dict(own=own, deranged=own - .1 - (spec if m else 0.), blank_own=.2 + (blank_extra if m else 0.), tokens=10, frames=100 + i,
                             recall=.5 + (spot if m else 0.) + rng.normal() * .01, recall_mismatched=.1,
                             wrist={rate: {side: base_wrist * (wrist if m else 1.) for side in ("pooled", "left", "right")} for rate in ("raw", "3hz")},
                             hypothesis="zzz qqq" if (m and bleu_bad) else " ".join(r["text"].split()[:4]), words=["go"], groups=[None])
            rows.append(dict(id=r["id"], forms=fr))
        if frames_at == k:
            rows[2]["forms"]["A"]["frames"] = 999
        out[k] = dict(kind="modality-read-draw", draw=k, smoke=False, rows=rows, plan_sha256="P")
    return out


def controls(shards, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, plan_sha256="P"), **kw) for k in shards}


def decide(mod=None, boot=200, shards=None, ctl=None, **kw):
    mod = mod or X
    shards = shards or draws(**kw)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "SET_SENTENCES", S_N)
        return mod.verdict(plan_for(), shards, ctl or controls(shards), RECORDS, {}, declared=DECLARED, res=None, boot=boot)


def test_non_inferiority_adopts_and_superiority_is_reported():
    o = decide(delta=-.005)
    assert not o["void"] and o["adopted"] and not o["primary"]["superior"] and o["primary"]["likelihood_margin"]["draws"] == 32
    o = decide(delta=.05)
    assert o["adopted"] and o["primary"]["superior"] and o["headline"]["superiority_claimed"] and "superior" in o["outcome"]
    o = decide(delta=-.05)
    assert not o["adopted"] and not o["primary"]["checks"]["non_inferior"] and "fails" in o["outcome"]


@pytest.mark.parametrize("kw,check", [
    (dict(spot=-.06), "spotting_guard"), (dict(spec=-.05), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"), (dict(wrist=2.), "wrist_floor"),
])
def test_each_guard_alone_blocks_adoption(kw, check):
    o = decide(delta=.02, **kw)
    assert o["primary"]["checks"][check] is False and not o["adopted"]
    assert all(v for c, v in o["primary"]["checks"].items() if c != check)


def test_the_margin_is_over_each_arms_own_blank():
    o = decide(delta=0., blank_extra=.1)
    assert o["primary"]["likelihood_margin"]["difference"] == pytest.approx(-.1, abs=.01) and not o["adopted"]


def test_the_bound_not_the_point_decides():
    o = decide(alternate=(.04, -.06), boot=400)
    lm = o["primary"]["likelihood_margin"]
    assert lm["difference"] > -.015 and not o["primary"]["checks"]["non_inferior"] and not o["adopted"]


def test_void_reasons_and_refusals():
    sh = draws()
    c = controls(sh)
    c[210]["reproduced"] = False
    assert decide(shards=sh, ctl=c)["void"]
    sh2 = draws()
    sh2[207]["rows"][3]["forms"]["A"]["blank_own"] += .005
    o = decide(shards=sh2)
    assert o["void"] and any("environment" in r for r in o["void_reasons"]) and not o["adopted"]
    sh3 = draws()
    sh3[205]["smoke"] = True
    assert decide(shards=sh3)["void"]
    assert decide(shards=draws(), ctl=controls(draws(), plan_sha256="Q"))["void"]
    for kw in (dict(rule_sha256="b" * 64), dict(code_digest="c" * 64)):
        with pytest.raises(SystemExit):
            decide(shards=draws(), ctl=controls(draws(), **kw))
    sh4 = draws()
    del sh4[232]
    with pytest.raises(SystemExit, match="not final"):
        decide(shards=sh4)


def test_the_verdict_refuses_another_bootstrap(monkeypatch):
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    with pytest.raises(SystemExit, match="10000"):
        X.run_verdict(types.SimpleNamespace(declared_sha=DECLARED, bootstrap=500, store="x", prefix="D", output_file="o"))


def test_the_primary_and_every_guard_are_read_at_their_declared_levels(monkeypatch):
    seen = []
    real, real_bleu = X.twoway, X.twoway_bleu
    monkeypatch.setattr(X, "twoway", lambda D, rs, *, level: (seen.append(level), real(D, rs, level=level))[1])
    monkeypatch.setattr(X, "twoway_bleu", lambda a, b, r, rs, *, level: (seen.append(("bleu", level)), real_bleu(a, b, r, rs, level=level))[1])
    decide(delta=.02, boot=40)
    assert seen[:6] == [.025, .025, .025, .025, ("bleu", .025), .025]     # primary, specific, spotting, cumulative, BLEU, sham


def test_the_cumulative_check_against_the_official_form_blocks_adoption():
    o = decide(delta=0., levers=-.03)                 # A+M is A's equal, but A sits 0.03 below the official form: A+M against O fails
    assert o["primary"]["checks"]["non_inferior"] and not o["primary"]["checks"]["cumulative_non_inferior"] and not o["adopted"]
    assert o["primary"]["cumulative"]["difference"] == pytest.approx(-.03, abs=.005)
    o = decide(delta=0., levers=.01)
    assert o["adopted"] and o["primary"]["levers_against_official"]["report_only"]
    assert o["primary"]["levers_against_official"]["difference"] == pytest.approx(.01, abs=.005)


def test_the_right_modal_sign_is_reported_against_the_sham():
    o = decide(delta=0., sham=-.1)
    rw = o["primary"]["sensitivity"]["right_against_sham"]
    assert rw["difference"] == pytest.approx(.1, abs=.01) and "right_against_sham" not in o["primary"]["checks"]


def test_the_deployment_caches_are_read_from_the_candidates_pinned_caches(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    caches = []
    for folder, names in (("phase-a/cache-w14b-r10", ["future", "maybe", "go"]), ("phase-b/cache-w14b-gains-val1000-n16", ["must", "maybe"])):
        body = json.dumps(dict(entries=[dict(entry=n) for n in names])).encode()
        key = f"{R20}/{folder}/index.json"
        inner.put(key, body)
        caches.append(dict(key=key, sha256=hashlib.sha256(body).hexdigest()))
    store = X.Store(inner)
    assert X.deployment_caches(store, dict(words=dict(caches=caches))) == {"future": ["phase-a"], "maybe": ["phase-a", "phase-b"], "must": ["phase-b"]}
    caches[0]["sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="not the pinned"):
        X.deployment_caches(store, dict(words=dict(caches=caches)))
    assert X.allowed(X.VAL1000_CACHE) and not X.allowed(X.VAL1000_CACHE.replace("index.json", "states/x.npz"))
    assert X.VAL1000_CACHE in {c["key"] for c in X.candidate()["words"]["caches"]}


def test_an_earlier_unknown_start_marker_of_the_pod_refuses(tmp_path, monkeypatch):
    assert earlier_marker_refuses(X, tmp_path, monkeypatch)


def test_the_sham_is_report_only_and_limits_the_claim():
    o = decide(delta=0., sham=-.1)
    assert o["adopted"] and not o["primary"]["sensitivity"]["sham_non_inferior"] and "no detectable harm" not in o["outcome"]
    o = decide(delta=0., sham=0.)
    assert o["adopted"] and o["primary"]["sensitivity"]["sham_non_inferior"] and "no detectable harm on v1 only" in o["outcome"]
    assert "sham" not in o["primary"]["checks"]


def test_the_bootstrap_resamples_videos_and_draws():
    draws_, w = X.resamples(4, ["a", "a", "b", "c", "c", "c"], 300, seed=1)
    assert draws_.shape == (300, 4) and w.shape == (300, 6)
    assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 3] == w[:, 5]) and np.all(w[:, [0, 2, 3]].sum(1) == 3)
    D = np.random.default_rng(0).normal(size=(4, 6))
    assert X.twoway(D, X.resamples(4, list("abcdef"), 200), level=.025)["difference"] == pytest.approx(D.mean(), abs=1e-6)


def test_sham_signs_replace_exactly_the_added_modal_signs_by_frequency_matched_non_modal_ones():
    entries = entries_for(RECORDS)
    modal = X.sham_labels()
    for s_ in entries["sentences"]:
        m, r = s_["arms"]["A+M"]["words"], s_["arms"]["A+R"]["words"]
        assert {k for k, (x, y) in enumerate(zip(m, r)) if x != y} == {k for k, _, _ in s_["sham"]} and s_["sham"]
        assert all(label in modal and sham not in modal for _, label, sham in s_["sham"])
    assert entries == entries_for(RECORDS)                            # seeded: the same every time
    rows = [dict(tokens=["i"], entry=None, kind="stop"), dict(tokens=["will"], entry="future", kind="exact"), dict(tokens=["go"], entry="go", kind="exact")]
    assert [r["entry"] for r in X.sham_rows(rows, [[0, "future", "rice"]])] == [None, "rice", "go"]
    with pytest.raises(SystemExit, match="not the modal sign"):
        X.sham_words(["go"], [[0, "future", "rice"]])


def test_the_plan_waits_for_every_stacked_cache(tmp_path):
    store = store_at(tmp_path)
    store._store.put(f"{S.PREFIX}/caches/draw201/index.json", b"{}")
    assert X.stacked_caches(store, [201]) == {"201": hashlib.sha256(b"{}").hexdigest()}
    with pytest.raises(SystemExit, match="plan waits"):
        X.stacked_caches(store, [201, 202])


def test_the_verdict_is_written_once_and_only_on_the_plan_this_code_makes(tmp_path, monkeypatch):
    store = store_at(tmp_path)
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    monkeypatch.setattr(X, "make_plan", lambda st: {"x": 1})
    args = types.SimpleNamespace(declared_sha=DECLARED, bootstrap=X.BOOT, store="x", prefix=X.PREFIX, output_file=str(tmp_path / "v.json"))
    store.put(f"{X.PREFIX}/inputs/plan.json", b"{}")
    with pytest.raises(SystemExit, match="stored plan"):
        X.run_verdict(args)
    store.put(f"{X.PREFIX}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="write-once"):
        X.run_verdict(args)


def test_a_rerun_needs_a_cause_and_a_racing_start_marker_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    assert rerun_without_cause_refuses(X, tmp_path / "a") and racing_start_refuses(X, tmp_path / "b", monkeypatch)


def test_modal_recovery_counts_the_items_each_arm_signs():
    res = dict(r10=VOCAB, options=OPTIONS)
    out = X.modal_recovery(RECORDS[:6], res, boot=200)
    assert out["report_only"] and out["signed"]["A+M"] > out["signed"]["A"] and out["difference_per_sentence"] > 0
    assert sum(out["states"]["A"].values()) == sum(out["states"]["A+M"].values()) == out["items"]


def test_the_power_simulation_holds_its_level_and_reports_the_joint_pass():
    out = X.simulate(.27, 2.39, reps=60, boot=200)
    assert set(out) >= {"level", "p1", "p2", "specific", "spotting", "bleu", "cumulative", "joint"} and out["level"] <= .1
    assert out["p1"] >= out["p2"] and out["joint"] <= min(out[c] for c in ("p1", "specific", "spotting", "bleu", "cumulative"))
    assert X.planned_clusters() .count(0) == 2 and max(X.planned_clusters()) + 1 == 403 and len(X.planned_clusters()) == 600


# ---- first read stands, uploads ----------------------------------------------------------------------------------------------------

def store_at(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    return X.Store(DirectoryStore(tmp_path / "s"))


def test_preflight_keeps_first_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    digest = "d" * 64
    D = X.PREFIX
    store = store_at(tmp_path)
    store.put(f"{D}/caches/draw201/index.json", b"{}")
    store.put(f"{D}/draws/draw201/control.json", json.dumps(dict(code_digest=digest, environment=PLACE)).encode())
    assert X.check_rerun(store, D, 0, digest, PLACE, None, tmp_path / "o") == [k for k in X.PODS[0] if k != 201]
    store.put(f"{D}/partial/20261222T010000Zp0/draw203/run-draw203.json", b"{}")
    with pytest.raises(SystemExit, match="first read stands"):
        X.check_rerun(store, D, 0, digest, PLACE, "cause", tmp_path / "o")
    assert 203 not in X.check_rerun(store, D, 0, digest, PLACE, "cause", tmp_path / "o2", recover=("partial/20261222T010000Zp0/draw203",))
    with pytest.raises(SystemExit, match="other code"):
        X.check_rerun(store, D, 0, "e" * 64, PLACE, "cause", tmp_path / "o3", recover=("partial/20261222T010000Zp0/draw203",))
    store.put(f"{D}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="stands outside"):
        X.check_rerun(store, D, 0, digest, PLACE, "cause", tmp_path / "o4")


def test_a_void_stops_every_pod_and_any_rerun(tmp_path, monkeypatch):
    store = store_at(tmp_path)
    monkeypatch.setattr(X, "open_store", lambda spec: store)
    D = X.PREFIX
    assert X.run_others(types.SimpleNamespace(store="x", prefix=D, run="20261222T010000Zp1")) == 0
    store.put(f"{D}/void/draw203-x.json", b"{}")
    with pytest.raises(SystemExit, match="void"):
        X.run_others(types.SimpleNamespace(store="x", prefix=D, run="20261222T010000Zp1"))
    with pytest.raises(SystemExit, match="voided"):
        X.check_rerun(store, D, 1, "d" * 64, PLACE, "c", tmp_path / "o")


def test_uploads_commit_each_draw_with_its_control_last_and_the_verdict_last():
    rels = ["draw201/control.json", "draw201/run-draw201.json", "draw201/recovered-from.json", "verdict.json", "plan.json"]
    assert sorted(rels, key=X.upload_rank) == ["draw201/recovered-from.json", "plan.json", "draw201/run-draw201.json", "draw201/control.json",
                                               "verdict.json"]
    assert X.pod_of_run("20261222T010000Zp1") == 1 and X.pod_of_run("20261222T010000Zp2") is None


# ---- mutants ---------------------------------------------------------------------------------------------------------------------

def rerun_without_cause_refuses(mod, tmp_path) -> bool:
    store = store_at(tmp_path)
    D, digest = mod.PREFIX, "d" * 64
    store.put(f"{D}/started/v1-{digest}-20261222T010000Zp0.json", b"{}")
    store.put(f"{D}/logs/20261222T010000Zp0.log", b"x")
    if not refuses(lambda: mod.check_rerun(store, D, 0, digest, PLACE, None, tmp_path / "o"), "rerun-cause"):
        return False
    return bool(mod.check_rerun(store, D, 0, digest, PLACE, "pod gone", tmp_path / "o2"))


def earlier_marker_refuses(mod, tmp_path, mp) -> bool:
    """A start marker of the same pod already standing (not named in this run's rerun record): the start refuses before writing."""
    store = store_at(tmp_path)
    store.put(f"{mod.PREFIX}/started/v1-{'e' * 64}-20261222T000000Zp0.json", b"{}")
    mp.setattr(mod, "open_store", lambda spec: store)
    args = types.SimpleNamespace(store="x", prefix=mod.PREFIX, run="20261222T010000Zp0", out_dir=str(tmp_path / "o"))
    return refuses(lambda: mod.run_start(args), "another start of pod 0's read") and len(store.list(f"{mod.PREFIX}/started/")) == 1


def racing_start_refuses(mod, tmp_path, mp) -> bool:
    """A second start marker of the same pod appearing while this one is written: the start refuses."""
    inner = store_at(tmp_path)
    D = mod.PREFIX

    class Racing(X.Store):
        def put(self, key, payload):
            out = inner.put(key, payload)
            if "/started/" in key and "Zp0" in key:
                inner.put(f"{D}/started/v1-{'e' * 64}-20261222T010001Zp0.json", b"{}")
            return out
    racing = Racing(inner._store)
    mp.setattr(mod, "open_store", lambda spec: racing)
    args = types.SimpleNamespace(store="x", prefix=D, run="20261222T010000Zp0", out_dir=str(tmp_path / "o"))
    return refuses(lambda: mod.run_start(args), "same time")


MUTANTS = [
    ('non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN)', 'non_inferior=bool(lik["difference"] > -NI_MARGIN)'),
    ('non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN)', 'non_inferior=bool(lik["lower_adjusted"] > -2 * NI_MARGIN)'),
    ('bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN)', 'bleu_guard=True'),
    ('spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR)', 'spotting_guard=True'),
    ('sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN)', 'sentence_specific=True'),
    ('                  wrist_floor=wrist["passes"], cumulative', '                  wrist_floor=True, cumulative'),
    ('    lik = diff("A+M", "A", "margin")', '    lik = diff("A+M", "A", "own")'),
    ('    lik = diff("A+M", "A", "margin")', '    lik = diff("A+M", "A", "margin", .05)'),
    ('    adopted = primary["passes"]', '    adopted = primary["checks"]["non_inferior"]'),
    ('            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for a, b in zip(blank, first[1])):', '            if False:'),
    ('        if c.get("reproduced") is not True:', '        if False:'),
    ('    if present and digests != {code_digest()}:', '    if False:'),
    ('    if "reserve" in key.lower():\n        return False\n', ''),
    ('        return int(m.group(1)) in DRAWS', '        return True'),
    ('    return key in exact or key.startswith(prefixes)', '    return True'),
    ('            counts["excluded_text"] += 1', '            pass'),
    ('        if r["yid"] in videos:', '        if False:'),
    ('        if not by_modality(rec):\n            counts["differ_outside_modal"] += 1\n            continue', '        if False:\n            pass'),
    ('        if taken[r["yid"]] >= per_video:', '        if False:'),
    ('    if b & e:\n', '    if False:\n'),
    ('        if not by_modality(want):', '        if False:'),
    ('        if len({x.get("frames") for x in forms.values()}) != 1:', '        if False:'),
    ('        if not subs or replaced != sham', '        if not subs'),
    ('            if x.get("words") != want["arms"][arm]["words"]:', '            if False:'),
    ('    return {"O": None, "A": a, "A+M": dict(a, fix_targets=frozenset(union["fix_targets"]), modality=True)}',
     '    return {"O": None, "A": a, "A+M": dict(a, fix_targets=frozenset(union["fix_targets"]))}'),
    ('        if not store.exists(key):\n            raise SystemExit(f"{key} is not stored: the plan waits',
     '        if False:\n            raise SystemExit(f"{key} is not stored: the plan waits'),
    ('    if plan_raw != json.dumps(make_plan(store), indent=1, sort_keys=True, default=float).encode():', '    if False:'),
    ('    if store.exists(f"{base}verdict.json"):\n        raise SystemExit("the verdict stands (write-once)")',
     '    if False:\n        raise SystemExit("the verdict stands (write-once)")'),
    ('    if earlier and not cause:', '    if False:'),
    ('    if store.exists(key) or others:', '    if store.exists(key):'),
    ('    right_vs_wrong = diff("A+M", "A+R", "margin")', '    right_vs_wrong = diff("A+R", "A", "margin")'),
    ("    if others:\n        raise SystemExit(f\"{others[0]}: another start of pod {pod}'s read at the same time\")",
     "    if False:\n        raise SystemExit(f\"{others[0]}: another start of pod {pod}'s read at the same time\")"),
    ('    if bs.get("draw") != draw or es.get("draw") != draw:', '    if False:'),
    ('            if frames != first[2]:', '            if False:'),
    ('cumulative_non_inferior=bool(cumulative["lower_adjusted"] > -CUM_MARGIN)', 'cumulative_non_inferior=True'),
    ('    cumulative = diff("A+M", "O", "margin")', '    cumulative = diff("A+M", "A", "margin")'),
    ('            r = dict(r, entry=at[j], via="sham") if j in at else r', '            pass'),
    ('    picks = rng.integers(0, len(ids), (boot, len(ids)))', '    picks = rng.integers(0, len(ids), (boot, len(ids))) * 0'),
]


def refuses(fn, match: str = "") -> bool:
    """True only when ``fn`` refuses (SystemExit) with ``match`` in its message; any other outcome or error is False."""
    try:
        fn()
    except SystemExit as error:
        return match in str(error)
    except Exception:
        return False
    return False


def battery(mod) -> bool:
    """The decision and hygiene expectations, on a module built from (possibly mutated) source; True when every one holds."""
    opts = mod.arm_options(V1, UNION)
    try:
        assert decide(mod, delta=-.005)["adopted"]
        assert not decide(mod, delta=-.05)["adopted"]
        assert not decide(mod, alternate=(.04, -.06), boot=400)["adopted"]
        for kw in (dict(spot=-.06), dict(spec=-.05), dict(bleu_bad=True), dict(wrist=2.), dict(blank_extra=.1)):
            assert not decide(mod, delta=.02, **kw)["adopted"], kw
        sh = draws()
        sh[207]["rows"][3]["forms"]["A"]["blank_own"] += .005
        assert decide(mod, shards=sh)["void"]
        c = controls(draws())
        c[210]["reproduced"] = False
        assert decide(mod, shards=draws(), ctl=c)["void"]
        assert refuses(lambda: decide(mod, shards=draws(), ctl=controls(draws(), code_digest="c" * 64)))
        for key in ("acquisition/x/reserve/y.json", f"{X.PREFIX}/inputs/reserve.json", f"{R20}/stacked-read/caches/draw233/index.json",
                    f"{R20}/stacked-read/verdict.json"):
            assert not mod.allowed(key), key
        seen, real = [], mod.twoway
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "twoway", lambda D, rs, *, level: (seen.append(level), real(D, rs, level=level))[1])
            decide(mod, delta=.02, boot=40)
        assert seen[:4] == [.025, .025, .025, .025]
        assert not decide(mod, delta=0., levers=-.03)["adopted"]
        assert decide(mod, delta=0., levers=-.005)["adopted"]
        assert decide(mod, shards=draws(frames_at=209))["void"]
        _, w = mod.resamples(2, ["a", "b", "c"], 50, seed=0)
        assert np.all(w.sum(1) == 3) and all(w[:, j].std() > 0 for j in range(3))
        rows = [dict(tokens=["i"], entry=None, kind="stop"), dict(tokens=["will"], entry="future", kind="exact"),
                dict(tokens=["go"], entry="go", kind="exact")]
        assert [r["entry"] for r in mod.sham_rows(rows, [[0, "future", "rice"]])] == [None, "rice", "go"]
        import tempfile
        with tempfile.TemporaryDirectory() as t, pytest.MonkeyPatch.context() as mp:
            t = Path(t)
            st = store_at(t / "s")
            st._store.put(f"{S.PREFIX}/caches/draw201/index.json", b"{}")
            assert refuses(lambda: mod.stacked_caches(st, [201, 202]), "plan waits")
            mp.setattr(mod, "rule_sha256", lambda: "r" * 64)
            assert rerun_without_cause_refuses(mod, t / "a")
            assert racing_start_refuses(mod, t / "b", mp)
            assert earlier_marker_refuses(mod, t / "e", mp)
            st = store_at(t / "v")
            mp.setattr(mod, "check_declared", lambda sha: DECLARED)
            mp.setattr(mod, "open_store", lambda spec: st)
            mp.setattr(mod, "make_plan", lambda s_: {"x": 1})
            args = types.SimpleNamespace(declared_sha=DECLARED, bootstrap=mod.BOOT, store="x", prefix=mod.PREFIX, output_file=str(t / "v.json"))
            st.put(f"{mod.PREFIX}/inputs/plan.json", b"{}")
            assert refuses(lambda: mod.run_verdict(args), "stored plan")
            st.put(f"{mod.PREFIX}/verdict.json", b"{}")
            assert refuses(lambda: mod.run_verdict(args), "write-once")
        assert mod.cache_misses(cache(["go"], draw=202), cache(["future"], draw=202), 201, ["go", "future"])
        sub = entries_for(RECORDS[:6])["sentences"][0]
        assert sub["arms"]["A+R"]["words"] != sub["arms"]["A+M"]["words"]
        assert decide(mod, delta=0., sham=-.1)["primary"]["sensitivity"]["right_against_sham"]["difference"] > .05
        o = decide(mod, delta=.0, levers=-.1, blank_extra=.1)
        assert o["primary"]["checks"]["non_inferior"] is False
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "arm_record", lambda t, v, o: dict(arms={}, changed=[0], modal=[1], differ=True))
            out, counts = mod.eligible([oasl("vz", "yz", "I will go home.")], {}, set(), VOCAB, opts)
        assert out == [] and counts["differ_outside_modal"] == 1
        rec = mod.arm_record("I will go home.", VOCAB, opts)
        assert rec["arms"]["A+M"]["words"] == ["future", "go", "home"]
        from round20_lib import text_key
        rows = [oasl("va", "ya", "I will go home."), oasl("vb", "yb", "Will the d20 go home?"), oasl("vc", "YT", "We will go home."),
                oasl("vd", "yd", "I will eat rice.")]
        out, counts = mod.eligible(rows, {"d20": {text_key("Will the d20 go home?")}}, {"YT"}, VOCAB, opts)
        assert [r["vid"] for r in out] == ["va", "vd"] and counts["excluded_text"] == 1
        rows = [dict(oasl(f"v{i}", "y0", "t"), record={}) for i in range(5)] + [dict(oasl("w", "y1", "t"), record={})]
        assert refuses(lambda: mod.draw_set(rows, n=4, per_video=2))
        assert mod.cache_misses(cache(["go"]), cache(["go"]), 201, ["go"])
        bad = mod.arm_record("I will go home.", VOCAB, opts)
        bad["changed"] = [0, 1, 2]
        plan, entries = plan_for(), entries_for(RECORDS[:6])
        good = shard_for(201, entries, plan)
        e2 = json.loads(json.dumps(entries))
        e2["sentences"][0]["changed"] = [0, 1]
        assert mod.control_rows(good, plan, dict(e2, _sha256="E"), draw=201)
        sh = json.loads(json.dumps(good))
        sh["rows"][1]["forms"]["A+M"]["frames"] = 101
        assert mod.control_rows(sh, plan, entries, draw=201)
        sh = json.loads(json.dumps(good))
        sh["rows"][0]["forms"]["A+M"]["words"] = ["go", "home"]
        assert mod.control_rows(sh, plan, entries, draw=201)
        e3 = json.loads(json.dumps(entries))
        e3["sentences"][0]["arms"]["A+R"]["words"][e3["sentences"][0]["sham"][0][0]] = "zzz"
        sh = json.loads(json.dumps(good))
        sh["rows"][0]["forms"]["A+R"]["words"] = e3["sentences"][0]["arms"]["A+R"]["words"]
        assert any("sham" in m for m in mod.control_rows(sh, plan, dict(e3, _sha256="E"), draw=201))
        return True
    except (AssertionError, SystemExit, KeyError, IndexError, TypeError, ValueError):
        return False


def module_from(source: str):
    mod = types.ModuleType("modality_read_mutant")
    mod.__file__ = str(ROOT / "scripts/modality_read.py")
    exec(compile(source, "modality_read_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))


# ---- the job -----------------------------------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_order():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ('EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}', "smoke-check --output-file", 'cache 201 "$D/smoke/cache-$RUN"', '--void-prefix "$D/void"',
                   'MR_CACHE_ONLY', '--store-key "$D/inputs/plan.json"', 'run start --prefix "$D" --run "$RUN"', 'run others --prefix "$D"',
                   '"$D/partial/$RUN"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-7200}', '--store-key "$D/inputs/entries.json"', 'MODALITY-READ-DONE',
                   '> "$W/quiet/$name.log" 2>&1', 'BUDGET_SECONDS=${BUDGET_SECONDS:-237600}', 'case "$POD" in 0|1)', '--extra-cache-key'):
        assert needle in job, needle
    smoke = job.index("smoke-check --output-file")
    declared = job.index('[ -n "${MR_DECLARED:-}" ] || { alert "MR_DECLARED is not set: no declared read')
    assert smoke < declared < job.index("run preflight") < job.index('--store-key "$D/inputs/plan.json"') < job.index("run start")
    assert job.index("MR_CACHE_ONLY:-0") < job.index('--store-key "$D/inputs/plan.json"')
    assert job.index('upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k"') > job.index('read_draw "$k"')
    assert "make_store" not in job                                     # every store access goes through the guarded store


def test_the_word_cache_accepts_the_extra_entries_at_the_stacked_draws(tmp_path):
    import round20_word_cache as WC
    entries = tmp_path / "e.json"
    entries.write_text(json.dumps(dict(entries={"maybe": 1.2})))
    sha = hashlib.sha256(entries.read_bytes()).hexdigest()
    got = WC.select_entries(types.SimpleNamespace(entries_file=str(entries), entries_sha256=sha, mix_key="M", mix_sha256="S"), None)
    assert got[0] == ["maybe"]
