"""The evaluator diagnostics (scripts/evaluator_diagnostics.py, signtranslator/eval/content_words.py, runpod/fleet/evaluator_diagnostics.sh):
content words and their recovery, the plan's signed positions, the taxonomy's order, the bootstrap ratio, the control subset, the store's
hygiene, the controls' checks, the report's rendering and the job's shape. Report only. No R2, no GPU, no instrument."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluator_diagnostics as E  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation.compositional import normalise, selection_details  # noqa: E402

LEX = CW.load_lexicon()


def classes(text):
    return [(r["token"], r["cls"]) for r in CW.classify(text, LEX)]


# ---- content words ---------------------------------------------------------------------------------------------------------------------

def test_function_negation_modal_and_content_classes():
    got = dict(classes("We can't go to the old school because she should not drive quickly."))
    assert got["we"] == got["to"] == got["the"] == got["because"] == got["she"] == "function"
    assert got["can't"] == got["not"] == "negation"
    assert got["should"] == "modal"
    assert got["go"] == got["drive"] == "verb"
    assert got["old"] == "adj" and got["school"] == "noun" and got["quickly"] == "adv"


def test_names_by_capital_not_at_a_sentence_start():
    got = classes("Yesterday Harry met Meghan. Today they rest in Texas.")
    d = dict(got)
    assert d["harry"] == d["meghan"] == d["texas"] == "name"
    assert d["yesterday"] != "name" and d["today"] != "name"          # sentence starts, held by the lexicon
    assert dict(classes("I THINK THE NAD WILL VOTE."))["think"] != "name"   # a caption mostly in capitals: no capital-based names


def test_numbers_and_spaced_contraction_fragments():
    d = dict(classes("They bought 2,000 tickets on the 3rd day, didn t they? Seven came."))
    assert d["2"] == "number" and d["000"] == "function" and d["3rd"] == "number" and d["seven"] == "number"
    assert d["didn"] == "negation" and d["t"] == "function"


def test_cased_tokens_line_up_with_normalise():
    for text in ["Don’t stop — it's 7:30 p.m., OK?", "Meghan's decision", "e-mail the C.E.O. now", "Café au lait"]:
        assert [t for t, _, _ in CW.cased_tokens(text)] == normalise(text)


def test_recovery_by_token_lemma_and_number_value():
    keys = CW.hypothesis_keys("I saw twenty five children and found 8 dogs; she went home.", LEX)
    unit = {r["token"]: r for r in CW.classify("We see the child, find 25 dogs and eight cats, then go away.", LEX)}
    assert CW.recovered(unit["see"], keys)            # saw -> see (another candidate lemma)
    assert CW.recovered(unit["child"], keys)          # children -> child
    assert CW.recovered(unit["find"], keys)           # found -> find
    assert CW.recovered(unit["25"], keys)             # twenty five -> 25
    assert CW.recovered(unit["eight"], keys)          # 8 -> eight
    assert CW.recovered(unit["go"], keys)             # went -> go
    assert not CW.recovered(unit["cats"], keys)
    assert not CW.recovered(unit["away"], keys)


def test_number_key():
    assert CW.number_key("8") == CW.number_key("eight") == "8"
    assert CW.number_key("third") == CW.number_key("3rd") == "3th"
    assert CW.number_key("dog") is None


def test_lexicon_is_committed_and_wordnet():
    lex = json.loads(CW.LEXICON_FILE.read_text())
    assert lex["source"].startswith("WordNet 3.0")
    assert lex["words"]["children"][:2] == ["n", "child"]
    assert all(pos in "nvasr" for pos, _, _ in lex["words"].values())


# ---- the plan's signed positions ---------------------------------------------------------------------------------------------------------

def test_signed_positions_follow_rows_and_continuations():
    rows = [dict(tokens=["she"], entry="she", kind="exact"),
            dict(tokens=["shouldn't"], entry="should", kind="exact", via="contraction"),
            dict(tokens=[], entry="not", kind="exact", via="contraction"),
            dict(tokens=["have", "to"], entry="must", kind="exact", via="modality"),
            dict(tokens=["25"], entry=None, kind="unmatched", via="number"),
            dict(tokens=["orders"], entry="order", kind="fallback"),
            dict(tokens=["the"], entry=None, kind="stop")]
    pos = E.signed_positions(rows)
    assert [p["signed"] for p in pos] == [True, True, True, True, False, True, False]
    assert [E.plan_status(p) for p in pos] == ["signed_exact", "signed_mapped", "signed_mapped", "signed_mapped", "dropped_unmatched",
                                               "signed_fallback", "dropped_stop"]
    with pytest.raises(ValueError):
        E.signed_positions([dict(tokens=[], entry="not", kind="exact")])


def test_sentence_units_on_the_official_selection():
    vocab = {"go": 1., "school": 1., "tomorrow": 1., "order": 1.}
    text = "Tomorrow Harry goes to school with orders."
    units = {u["token"]: u for u in E.sentence_units(text, selection_details(text, vocab), LEX)}
    assert units["tomorrow"]["signed"] and units["goes"]["status"] == "signed_fallback" and units["orders"]["entry"] == "order"
    assert units["harry"]["cls"] == "name" and units["harry"]["status"] == "dropped_unmatched"
    assert "to" not in units and "with" not in units


def test_selection_rows_must_cover_the_text():
    with pytest.raises(SystemExit):
        E.sentence_units("two words", [dict(tokens=["two"], entry=None, kind="unmatched")], LEX)


# ---- taxonomy --------------------------------------------------------------------------------------------------------------------------

def unit(signed, hits, prior=0., blank=None, cls="noun"):
    return dict(signed=signed, hits=np.array(hits, bool), prior=prior, blank=blank, cls=cls, lemma="x", alts=[], token="x")


@pytest.mark.parametrize("u, want", [
    (unit(False, [1, 1, 1, 1]), "a_vocabulary_miss"),                 # recovered or not, an unsigned word is a vocabulary miss
    (unit(True, [0, 0, 0, 0]), "b_signed_never_recovered"),
    (unit(True, [1, 0, 0, 0]), "c_signed_some_draws"),
    (unit(True, [1, 1, 1, 1]), "recovered"),
    (unit(True, [1, 0, 0, 0], prior=.2), "d_evaluator_artefact"),     # .25 <= .2 + .1
    (unit(True, [1, 1, 0, 0], prior=.2), "c_signed_some_draws"),      # .5 > .3
    (unit(True, [0, 0, 0, 0], prior=.06), "d_evaluator_artefact"),
    (unit(True, [0, 0, 0, 0], prior=.04), "b_signed_never_recovered"),  # below the artefact floor
    (unit(True, [1, 0, 0, 0], prior=0., blank=1.), "d_evaluator_artefact"),  # the blank writes it
    (unit(True, [1, 1, 1, 1], prior=0., blank=1.), "d_evaluator_artefact"),  # the blank writes it too: no evidence
])
def test_category_order(u, want):
    assert E.category(u) == want


def test_missing_mass():
    assert E.missing_mass(unit(True, [1, 0, 0, 0])) == .75
    assert E.missing_mass(unit(True, [1, 0, 0, 0], prior=.2)) == pytest.approx(.95)
    assert E.missing_mass(unit(False, [0, 0, 0, 0])) == 1.


# ---- bootstrap ------------------------------------------------------------------------------------------------------------------------

def test_ratio_point_is_the_draw_mean_of_pooled_ratios_and_the_interval_covers_it():
    rng = np.random.default_rng(0)
    den = rng.integers(1, 6, (32, 40)).astype(float)
    num = np.minimum(den, rng.integers(0, 3, (32, 40))).astype(float)
    rs = E.resamples([f"v{i // 2}" for i in range(40)], 400)
    got = E.ratio(num, den, rs)
    assert got["value"] == round(float(np.mean(num.sum(1) / den.sum(1))), 4)
    assert got["ci95"][0] <= got["value"] <= got["ci95"][1]
    assert got["words"] == int(den[0].sum())
    d = E.ratio_difference(num, den, num, den, rs)
    assert d["value"] == 0 and d["ci95"] == [0, 0]


def test_resamples_take_videos_as_clusters():
    draws, w = E.resamples(["a", "a", "b"], 50)
    assert draws.shape == (50, len(E.DRAWS))
    assert np.array_equal(w[:, 0], w[:, 1])           # two sentences of one video share a weight


# ---- controls ----------------------------------------------------------------------------------------------------------------------------

def entries_of(n):
    out = []
    for i in range(n):
        words = ["a", "b", "c"] if i % 3 else ["a", "b"]
        out.append(dict(id=f"s{i}", stratum="natural" if i % 4 else "changed", forms={"R": dict(words=words)}))
    return dict(sentences=out)


def test_control_subset_is_fixed_natural_and_long_enough(monkeypatch):
    monkeypatch.setattr(E, "CONTROL_SENTENCES", 50)
    e = entries_of(400)
    idx = E.control_subset(e)
    assert idx == sorted(idx) and len(idx) == 50 and idx == E.control_subset(e)
    for i in idx:
        s = e["sentences"][i]
        assert s["stratum"] == "natural" and len(s["forms"]["R"]["words"]) >= E.CONTROL_MIN_WORDS
    monkeypatch.setattr(E, "CONTROL_SENTENCES", 10 ** 6)
    with pytest.raises(SystemExit):
        E.control_subset(e)


def test_control_constants():
    assert E.CONTROL_DRAWS == (201, 209, 217, 225) and set(E.CONTROL_DRAWS) <= set(E.DRAWS)
    assert E.SMOKE_DRAW in E.CONTROL_DRAWS
    assert E.CONTROLS == ("normal", "reversed", "hands_masked")


def test_same_wrist_and_check_failures():
    a = {"raw": {"left": 1., "right": None}, "3hz": {"left": 2., "right": 1.}}
    assert E.same_wrist(a, a) == 0
    assert E.same_wrist(a, {"raw": {"left": 1.5, "right": None}, "3hz": {"left": 2., "right": 1.}}) == .5
    assert E.same_wrist(a, {"raw": {"left": 1., "right": 3.}, "3hz": {"left": 2., "right": 1.}}) == np.inf
    good = dict(normal_cores=True, normal_windows=True, normal_frames=True, normal_wrist_max_diff=0., reversed_frames=True,
                reversed_cores=True, reversed_windows=True, masked_kept=True, masked_hands_constant=True, masked_hands_changed=True)
    assert E.check_failures(good) == []
    assert E.check_failures(dict(good, reversed_cores=False)) == ["reversed_cores"]
    assert E.check_failures(dict(good, normal_wrist_max_diff=1e-3)) == ["normal_wrist_max_diff"]
    assert E.check_failures(dict(good, masked_hands_changed=False)) == ["masked_hands_changed"]


def test_blank_frames_cover_both_forms_on_the_used_strata():
    e = dict(sentences=[dict(stratum="natural", forms={"R": dict(frames=10), "R+P": dict(frames=12)}),
                        dict(stratum="names", forms={"R": dict(frames=99), "R+P": dict(frames=98)}),
                        dict(stratum="changed", forms={"R": dict(frames=10), "R+P": dict(frames=11)})])
    assert E.blank_frames(e) == [10, 11, 12]


# ---- store hygiene ----------------------------------------------------------------------------------------------------------------------

class Dict:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d[k]

    def exists(self, k):
        return k in self.d

    def list(self, p):
        return [k for k in self.d if k.startswith(p)]

    def put(self, k, v):
        self.d[k] = v


def test_store_writes_once_and_only_under_its_prefix():
    s = E.Store(Dict())
    s.put(f"{E.PREFIX}/blanks.json", b"1")
    with pytest.raises(SystemExit):
        s.put(f"{E.PREFIX}/blanks.json", b"2")
    with pytest.raises(SystemExit):
        s.put(f"{E.MP_PREFIX}/draws/x.json", b"1")
    with pytest.raises(SystemExit):
        s.get(f"{E.R20}/reserve/anything.json")
    with pytest.raises(SystemExit):
        s.get(f"{E.R20}/phase-b/c20-whatever.json")
    assert E.allowed(E.shard_key(201)) and E.allowed(f"{E.PREFIX}/controls/draw201.json")


# ---- the report ---------------------------------------------------------------------------------------------------------------------------

def synthetic_payload():
    rng = np.random.default_rng(1)
    S_, K = 12, len(E.DRAWS)
    data = dict(records=[dict(id=f"s{i}", stratum=E.STRATA[i % 2], video=f"v{i // 3}", text="") for i in range(S_)],
                entries_sha256="e" * 64, plan_sha256="p" * 64)
    table = {}
    for f in E.FORMS:
        rows = []
        for i in range(S_):
            us = []
            for j, cls in enumerate(("noun", "verb", "name", "modal", "negation", "number")):
                signed = bool((i + j) % 2)
                us.append(dict(token=f"w{j}", lemma=f"w{j}", alts=[], cls=cls, signed=signed, entry=f"w{j}" if signed else None,
                               status="signed_exact" if signed else "dropped_unmatched",
                               hits=rng.random(K) < (.3 if signed else .02), mismatched=rng.random(K) < .02, prior=.01, blank=None))
            rows.append(us)
        table[f] = rows
    lex = dict(source="test")
    p = dict(kind="x", report_only=True, not_decided=E.NOT_DECIDED, forms=list(E.FORMS), strata=list(E.STRATA), draws=list(E.DRAWS),
             entries_sha256=data["entries_sha256"], plan_sha256=data["plan_sha256"], sets={}, lexicon=dict(file="f", sha256="l" * 64, source="t"),
             constants=dict(boot=50, prior_neighbours=E.PRIOR_NEIGHBOURS, artefact_min_rate=E.ARTEFACT_MIN_RATE, artefact_margin=E.ARTEFACT_MARGIN, seed=0),
             baselines=dict(blank=None), recall=E.recall_report(data, table, boot=50, has_blank=False),
             form_differences=E.form_differences(data, table, boot=50),
             taxonomy=E.taxonomy(data, table, written=frozenset({"w0"}), vocab={}), code_digest="c" * 64)
    return p, lex


def test_report_renders_aggregates_only():
    p, _ = synthetic_payload()
    md = E.markdown(p)
    assert "## 1. Content-word recall: R, natural" in md and "## 2. Failure taxonomy: R+P, changed" in md
    assert "Real signing is not available" in md and "report only" in md
    t = p["taxonomy"]["R"]["natural"]
    assert sum(c["words"] for c in t["categories"].values()) == t["content_words"]
    shares = [c["share_of_missing_mass"] for c in t["categories"].values()]
    assert sum(shares) == pytest.approx(1, abs=1e-3)


# ---- the job -------------------------------------------------------------------------------------------------------------------------------

def test_job_shape():
    job = (ROOT / E.JOB_FILE).read_text()
    subprocess.run(["bash", "-n", str(ROOT / E.JOB_FILE)], check=True)
    assert 'DRAWS="' + " ".join(str(k) for k in E.CONTROL_DRAWS) + '"' in job
    assert "EVALUATOR-DIAGNOSTICS-DONE" in job and "controls-run --smoke" in job and "start --run" in job
    assert job.index("controls-run --smoke") < job.index("start --run") < job.index("controls-blanks")
    assert "NVIDIA L40S" in job and "nvidia-smi" in job
    for forbidden in ("train", "c20", "reserve"):
        assert f"{forbidden}.py" not in job.lower()


def test_controls_summary_leaves_out_a_sentence_excluded_in_any_draw():
    subset = [3, 5, 8, 13]
    texts = {3: "The dog runs home.", 5: "Seven cats sleep.", 8: "Rain falls today.", 13: "Judges decide cases."}

    def row(i, k):
        forms = {c: dict(hypothesis="dog runs" if c == "normal" else "cat", own=-2. - (c != "normal") - .01 * k, deranged=-3., tokens=4,
                         frames=50) for c in E.CONTROLS}
        return dict(index=i, blank_own=-3.5, forms=forms)
    shards = {}
    for k in (201, 209):
        drop = {201: 8, 209: 13}[k]
        shards[k] = dict(subset=subset, rows=[row(i, k) for i in subset if i != drop],
                         excluded=[dict(index=drop, failed=["reversed_cores"])], reproduction={})
    recs = {i: dict(text=t, video=f"v{i}") for i, t in texts.items()}
    out = E.controls_summary(shards, recs, LEX, boot=50)
    assert out["sentences"] == 2 and out["excluded"]["sentences"] == [8, 13]
    assert out["excluded"]["by_draw"]["201"] == [dict(index=8, failed=["reversed_cores"])]
    assert out["controls"]["reversed"]["minus_normal"]["margin"]["difference"] == pytest.approx(-1)
    assert out["controls"]["normal"]["hypotheses_equal_to_normal"] == 1


def test_largest_remainder_ties_follow_position():
    """Why re-planning a reversed word list is not an order-only control: ``allocate`` breaks equal remainders by position, so mirrored
    weights can get mirrored frames that differ by one (the 8 of 200 sentences per draw the first job refused)."""
    from signtranslator.generation.compositional_grammar import allocate
    w = [1., 1., 1.]
    fwd, rev = allocate(w, 4, [1, 1, 1]), allocate(w[::-1], 4, [1, 1, 1])
    assert sum(fwd) == sum(rev) == 4 and fwd == rev == [2, 1, 1] and rev != fwd[::-1]
