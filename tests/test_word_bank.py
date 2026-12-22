"""The continuous-signing word bank (Track 2): the segmenter's core, its hygiene refusals, the validation metrics, the
utilities on the bank, and the pod script's run and merge on a local store with a stub selector."""
import ast
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import scripts.round15_stage2 as r2
import scripts.word_bank as job
from signtranslator.generation import compositional as comp
from signtranslator.generation import word_bank as wb
from signtranslator.generation import word_bank_tools as wt
from tests.test_compositional_baseline import full_state
from tests.test_round15_stage2 import TIMING

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 64


# ---- windows and reads ------------------------------------------------------------------------------------------------

def test_windows_cover_the_clip_with_padded_cuts():
    grid = wb.WindowGrid(core_seconds=(.25, .5), pad_seconds=.1, hop_frames=2, fps=24.)
    s = wb.window_spans(31, grid)
    assert s.shape[1] == 4 and len(np.unique(s, axis=0)) == len(s)
    for lo, hi, a, b in s:
        assert 0 <= lo <= hi < 31 and a == max(lo - 2, 0) and b == min(hi + 3, 31)
    assert {hi - lo + 1 for lo, hi, _, _ in s} == {6, 12}
    assert s[:, 1].max() == 30                         # the last frames are always covered
    assert wb.window_spans(3, grid).tolist() == [[0, 2, 0, 3]]     # shorter than every core: one whole-clip core
    assert wb.window_spans(0, grid).shape == (0, 4)


def brute_margins(logp, label):
    other = np.delete(logp, label, axis=1).max(1)
    return logp[:, label], logp[:, label] - other


def test_compact_reads_give_the_exact_scores_and_margins():
    rng = np.random.default_rng(0)
    logp = np.log(rng.dirichlet(np.ones(40), size=25)).astype(np.float32)
    logp[3, 7] = logp[3].max() + 1                    # label 7 top-1 in window 3
    c = wb.compact_reads(logp, [7, 11, 7])
    for lab in (7, 11):
        s, m = wb.label_reads(c, lab)
        bs, bm = brute_margins(logp.astype(np.float64), lab)
        assert np.allclose(s, bs, atol=1e-6) and np.allclose(m, bm, atol=1e-5)
    assert wb.label_reads(c, 7)[1][3] > 0
    with pytest.raises(KeyError):
        wb.label_reads(c, 12)


def test_location_margins_match_a_brute_force():
    rng = np.random.default_rng(1)
    spans = wb.window_spans(40)
    score = rng.normal(size=len(spans))
    loc = wb.location_margins(spans, score)
    for i, (lo, hi, _, _) in enumerate(spans):
        others = [score[j] for j, (a, b, _, _) in enumerate(spans) if b < lo or a > hi]
        assert loc[i] == pytest.approx(score[i] - max(others)) if others else loc[i] == math.inf


# ---- the assignment ---------------------------------------------------------------------------------------------------

def cand(word, lo, hi, score):
    return wb.Candidate(word, word.upper(), lo, hi, score, 0., 0.)


def brute(cands):
    best, best_set = (0, 0.), []
    for n in range(len(cands) + 1):
        for sub in itertools.combinations(cands, n):
            if len({c.word for c in sub}) != n:
                continue
            if any(not (a.hi < b.lo or b.hi < a.lo) for a, b in itertools.combinations(sub, 2)):
                continue
            v = (n, sum(c.score for c in sub))
            if v > best:
                best, best_set = v, sub
    return best


@pytest.mark.parametrize("seed", range(60))
def test_the_exact_assignment_is_optimal_on_random_instances(seed):
    rng = np.random.default_rng(seed)
    words = ["a", "b", "c", "d"][:rng.integers(1, 5)]
    cands = []
    for _ in range(rng.integers(1, 9)):
        lo = int(rng.integers(0, 30))
        cands.append(cand(str(rng.choice(words)), lo, lo + int(rng.integers(0, 8)), float(-rng.random() * 3)))
    chosen, method = wb.assign(cands)
    assert method == "exact"
    wb.check_disjoint([(c.lo, c.hi) for c in chosen])
    assert len({c.word for c in chosen}) == len(chosen)
    got = (len(chosen), sum(c.score for c in chosen))
    want = brute(cands)
    assert got[0] == want[0] and got[1] == pytest.approx(want[1])


def test_no_order_constraint_and_one_span_per_word():
    # English "cat dog": the signer signs DOG first; both are placed, each once, in time order
    cands = [cand("dog", 0, 5, -.2), cand("cat", 10, 15, -.3), cand("dog", 12, 14, -.1), cand("cat", 1, 3, -2.)]
    chosen, _ = wb.assign(cands)
    assert [(c.word, c.lo) for c in chosen] == [("dog", 0), ("cat", 10)]


def test_more_words_placed_beats_a_higher_score():
    chosen, _ = wb.assign([cand("a", 0, 20, -.01), cand("a", 0, 5, -2.), cand("b", 10, 15, -2.)])
    assert {c.word for c in chosen} == {"a", "b"}


def test_greedy_above_the_exact_limit_still_holds_the_invariants():
    cands = [cand(f"w{k}", 3 * k, 3 * k + 4, -k / 10) for k in range(15)]
    chosen, method = wb.assign(cands, exact_words=12)
    assert method == "greedy"
    wb.check_disjoint([(c.lo, c.hi) for c in chosen])
    assert len({c.word for c in chosen}) == len(chosen) > 0


def test_overlapping_spans_are_refused():
    with pytest.raises(wb.OverlapRefused):
        wb.check_disjoint([(0, 5), (5, 9)])            # inclusive frames: frame 5 shared
    with pytest.raises(wb.OverlapRefused):
        wb.check_disjoint([(4, 2)])
    wb.check_disjoint([(0, 5), (6, 9), (12, 12)])


# ---- segmentation end to end on planted reads ---------------------------------------------------------------------------

LABELS = ["CAT", "DOG", "HOUSE", "RUN", "BLUE", "NOISE"]


def planted_logp(spans, plants, classes=len(LABELS), base=-4.):
    """Log-probabilities: each planted (label id, lo, hi) wins windows by IoU with its span."""
    logp = np.full((len(spans), classes), base)
    logp[:, LABELS.index("NOISE")] = -.5
    for lab, lo, hi in plants:
        for i, (a, b, _, _) in enumerate(spans):
            iou = wb.frames_iou((a, b), (lo, hi))
            logp[i, lab] = max(logp[i, lab], np.log(max(iou, 1e-3)) * 3 - .05)
    logp -= np.log(np.exp(logp).sum(1, keepdims=True))
    return logp


def test_segment_finds_planted_words_in_signing_order_and_refuses_absent_ones():
    spans = wb.window_spans(96)
    plants = [(LABELS.index("DOG"), 10, 21), (LABELS.index("CAT"), 40, 51)]
    compact = wb.compact_reads(planted_logp(spans, plants), range(len(LABELS)))
    index = {g: i for i, g in enumerate(LABELS)}
    res = wb.segment(compact, spans, [("cat", "CAT"), ("dog", "DOG"), ("house", "HOUSE")], index,
                     wb.Gate(min_score=-1.5, min_margin=0.))
    got = {c.word: (c.lo, c.hi) for c in res["spans"]}
    assert set(got) == {"cat", "dog"}                  # HOUSE is never signed: not placed
    assert wb.frames_iou(got["dog"], (10, 21)) >= .5 and wb.frames_iou(got["cat"], (40, 51)) >= .5
    strict = wb.segment(compact, spans, [("cat", "CAT")], index, wb.Gate(min_score=-.01, min_margin=5.))
    assert strict["spans"] == []


def test_the_location_floor_refuses_a_word_seen_twice():
    spans = wb.window_spans(96)
    plants = [(LABELS.index("DOG"), 10, 21), (LABELS.index("DOG"), 60, 71)]
    compact = wb.compact_reads(planted_logp(spans, plants), range(len(LABELS)))
    index = {g: i for i, g in enumerate(LABELS)}
    loose = wb.segment(compact, spans, [("dog", "DOG")], index, wb.Gate(-1.5, 0.))
    tight = wb.segment(compact, spans, [("dog", "DOG")], index, wb.Gate(-1.5, 0., .5))
    assert len(loose["spans"]) == 1 and tight["spans"] == []


# ---- hygiene: signers, corpora, the selector -------------------------------------------------------------------------

@pytest.mark.parametrize("corpus", [wb.H2S_TWO_VIEW, wb.H2S_MONOCULAR])
@pytest.mark.parametrize("signer", ["c00", "c01", "c03", "c05", None, "c06", ""])
def test_how2sign_spans_from_evaluation_or_unknown_signers_are_refused(corpus, signer):
    with pytest.raises(wb.SignerRefused):
        wb.check_signer(corpus, signer)
    rec = dict(record(), corpus=corpus, signer=signer, path=wb.PATHS[corpus])
    with pytest.raises(wb.SignerRefused):
        wb.validate_record(rec)


def test_bank_signers_and_corpora():
    assert wb.check_signer(wb.H2S_TWO_VIEW, "c02") == "c02" and wb.check_signer(wb.H2S_MONOCULAR, "c04") == "c04"
    assert wb.check_signer(wb.YOUTUBE, "yt:UC123") == "yt:UC123"
    for corpus, signer in ((wb.YOUTUBE, "UC123"), (wb.YOUTUBE, None), (wb.ASLLRP, "Cory"), ("asllvd-text-v1", "x")):
        with pytest.raises(wb.SignerRefused):
            wb.check_signer(corpus, signer)
    with pytest.raises(wb.SignerRefused):
        wb.check_validation_signer("Ben")
    assert wb.check_validation_signer("Jonathan") == "Jonathan"


def record(**kw):
    base = dict(word="dog", label="DOG", corpus=wb.H2S_TWO_VIEW, clip_id="clip-1", signer="c02", path="two-camera",
                start_frame=10, end_frame=20, fps=24., score=-.3, margin=.5, loc_margin=1., caption_sha=SHA,
                state_sha256=SHA, bank_version=wb.BANK_VERSION)
    return dict(base, **kw)


def test_records_are_checked():
    wb.validate_record(record())
    bad = [dict(path="one-camera"), dict(start_frame=21), dict(start_frame=-1), dict(fps=24), dict(caption_sha="x"),
           dict(word=""), dict(corpus=wb.YOUTUBE, signer="c02", path="one-camera")]
    for kw in bad:
        with pytest.raises((ValueError, wb.SignerRefused)):
            wb.validate_record(record(**kw))
    with pytest.raises(ValueError):
        wb.validate_record({k: v for k, v in record().items() if k != "fps"})
    c = wb.Candidate("dog", "DOG", 3, 9, -.2, .4, math.inf)
    r = wb.bank_record(c, corpus=wb.YOUTUBE, clip_id="y", signer="yt:UC1", caption="A dog.", state_sha256=SHA)
    assert r["path"] == "one-camera" and r["loc_margin"] is None and r["caption_sha"] == wb.caption_sha("A dog.")
    with pytest.raises(wb.SignerRefused):
        wb.bank_record(c, corpus=wb.H2S_MONOCULAR, clip_id="h", signer="c03", caption="x", state_sha256=SHA)


def test_the_bank_refuses_overlaps_and_repeated_words_within_a_clip():
    assert wb.check_bank([record(), record(word="cat", label="CAT", start_frame=21, end_frame=30)])["records"] == 2
    with pytest.raises(wb.OverlapRefused):
        wb.check_bank([record(), record(word="cat", label="CAT", start_frame=20, end_frame=30)])
    with pytest.raises(ValueError):
        wb.check_bank([record(), record(start_frame=40, end_frame=50)])
    # the same clip on the other path is another clip id space only through its corpus
    wb.check_bank([record(), record(corpus=wb.H2S_MONOCULAR, path="one-camera")])


@pytest.mark.parametrize("run", wb.INSTRUMENT_RUNS + ("back-translator-state-t5-v1", "sign-recognizer-v3", "x"))
def test_instruments_and_other_runs_are_refused(run):
    with pytest.raises(wb.InstrumentRefused):
        wb.check_selector_run(run)


def test_the_selector_and_only_its_pinned_checkpoint():
    assert wb.check_selector_run(wb.SELECTOR_RUN, wb.SELECTOR_CHECKPOINT) == wb.SELECTOR_RUN
    with pytest.raises(wb.InstrumentRefused):
        wb.check_selector_run(wb.SELECTOR_RUN, "training-runs/sign-recognizer-v3d/checkpoints/step-00020000.pt")


class NoStore:
    def get(self, key):
        raise AssertionError(f"{key} was read")


@pytest.mark.parametrize("run", wb.INSTRUMENT_RUNS)
def test_the_loader_refuses_an_instrument_before_reading_anything(run):
    with pytest.raises(wb.InstrumentRefused):
        job.load_selector(NoStore(), run=run)
    with pytest.raises(wb.InstrumentRefused):
        job.selector_labels(NoStore(), run=run)


SEGMENTER_FILES = ("signtranslator/generation/word_bank.py", "signtranslator/generation/word_bank_tools.py",
                   "scripts/word_bank.py")
#: modules that load or define an instrument (v1, its parent, the mirror, recogniser v2's validation paths)
INSTRUMENT_MODULES = {"score_back_translation", "parent_lib", "path_read", "path_parts", "tok_v1", "tok_probes", "s2_lib",
                      "sensitivity_ladder", "parent_comp", "parent_controls", "symmetric_ft", "pilot_content_check",
                      "sentence_exposure_diagnostic", "round15_compose_eval", "round15_compositional",
                      "compositional_baseline", "validate_sign_recognizer", "sentence_word_spotting", "w3_read",
                      "stacked_read", "keypoint_back_translator", "train_back_translator",
                      "signtranslator.generation.motion_to_text", "signtranslator.generation.motion_to_text_t5",
                      "signtranslator.generation.keypoints_to_text_t5", "signtranslator.generation.state_to_text_t5"}


def imported_modules(path: Path) -> set:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            names.add(mod)
            names |= {f"{mod}.{a.name}" for a in node.names}
    return names


@pytest.mark.parametrize("name", SEGMENTER_FILES)
def test_the_segmenter_imports_no_instrument_module(name):
    names = imported_modules(ROOT / name)
    flat = {n.lstrip(".").replace("..", ".") for n in names} | {n.split(".")[-1] for n in names}
    hits = {m for m in INSTRUMENT_MODULES if m in flat or m.split(".")[-1] in flat}
    assert not hits, hits


@pytest.mark.parametrize("name", SEGMENTER_FILES)
def test_instrument_run_names_appear_only_in_the_refusal_list(name):
    text = (ROOT / name).read_text()
    for run in wb.INSTRUMENT_RUNS:
        if name.endswith("generation/word_bank.py"):
            assert text.count(f'"{run}"') == 1          # its one place: INSTRUMENT_RUNS
        else:
            assert run not in text


def test_importing_and_running_the_segmenter_loads_no_instrument_module():
    code = ("import sys; sys.path[:0] = ['.', 'scripts']\n"
            "import scripts.word_bank as job\n"
            "from signtranslator.generation import word_bank as wb\n"
            "import numpy as np\n"
            "s = wb.window_spans(48); c = wb.compact_reads(np.log(np.full((len(s), 4), .25)), [0, 1])\n"
            "wb.segment(c, s, [('a', 'A')], {'A': 0}, wb.Gate(-2., -1.))\n"
            "print('\\n'.join(sorted(sys.modules)))\n")
    out = subprocess.run([sys.executable, "-W", "error", "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.split()
    loaded = set(out) | {m.split(".")[-1] for m in out}
    assert not {m for m in INSTRUMENT_MODULES if m in loaded or m.split(".")[-1] in loaded}


# ---- candidates -------------------------------------------------------------------------------------------------------

def test_entry_label_is_round20_libs_rule():
    import scripts.round20_lib as lib
    labels = {"THANK YOU", "ALOT", "NEXT-TO", "DOG", "I", "ICE-CREAM", "ICECREAM"}
    for e in ("thank you", "a lot", "next to", "dog", "cat", "i", "ice cream", "cat dog"):
        assert wb.entry_label(e, labels) == lib.entry_label(e, labels)


def test_caption_candidates_follow_the_composition_selection():
    vocab = {"dog": 1., "run": 1., "house": 1., "i": 1., "thank you": 1., "blue": 1.}
    labels = {"DOG", "RUN", "I", "THANK YOU", "HOUSE"}
    text = "Thank you! The dogs ran to the blue house, I run with the dog."
    c = wb.caption_candidates(text, vocab, labels)
    assert c["entries"] == list(dict.fromkeys(comp.select_words(text, vocab)))     # single letters never matched
    assert c["entries"] == ["thank you", "dog", "blue", "house", "run"]
    assert c["candidates"] == [("thank you", "THANK YOU"), ("dog", "DOG"), ("house", "HOUSE"), ("run", "RUN")]
    assert c["unlabelled"] == ["blue"]                 # no selector label: counted, never spotted
    assert wb.caption_candidates("", vocab, labels)["candidates"] == []


# ---- validation metrics -----------------------------------------------------------------------------------------------

def test_score_clip_precision_recall_and_iou():
    truth = [("DOG", 1., 1.5), ("CAT", 2., 2.4), ("CAT", 3., 3.4)]
    rows = wt.score_clip([("DOG", 1.05, 1.55), ("CAT", 3.25, 3.65), ("SUN", 0., .3)], truth, ["DOG", "CAT", "SUN", "MOON"])
    by = {r["label"]: r for r in rows}
    assert by["DOG"]["correct"] and by["DOG"]["iou"] == pytest.approx(.45 / .55)
    assert by["CAT"]["emitted"] and not by["CAT"]["correct"]          # IoU 0.15 / 0.65 < 0.5: mislocated
    assert by["SUN"]["emitted"] and not by["SUN"]["present"] and not by["SUN"]["correct"]
    assert not by["MOON"]["emitted"] and not by["MOON"]["present"]
    s = wt.summarise([rows], boot=0)
    assert (s["precision"], s["recall"], s["emitted_absent"], s["emitted_mislocated"]) == (round(1 / 3, 4), .5, 1, 1)
    with pytest.raises(ValueError):
        wt.score_clip([("X", 0, 1)], truth, ["DOG"])
    with pytest.raises(ValueError):
        wt.score_clip([("DOG", 0, 1), ("DOG", 2, 3)], truth, ["DOG"])


def test_summarise_intervals_and_per_word():
    rows = [wt.score_clip([("A", 0., 1.)], [("A", 0., 1.)], ["A", "B"]) for _ in range(5)] + \
           [wt.score_clip([("B", 0., 1.)], [("A", 0., 1.)], ["A", "B"])]
    s = wt.summarise(rows, boot=200)
    assert s["precision"] == round(5 / 6, 4) and s["recall"] == round(5 / 6, 4)
    assert s["precision_ci95"][0] <= s["precision"] <= s["precision_ci95"][1]
    pw = wt.per_word(rows)
    assert pw["A"] == dict(present=6, emitted=5, correct=5, precision=1., recall=round(5 / 6, 4))
    assert pw["B"]["precision"] == 0. and pw["B"]["recall"] is None


def gate_row(score, margin, p, r, e, loc=None):
    return dict(gate=dict(min_score=score, min_margin=margin, min_loc_margin=loc), precision=p, recall=r, emitted=e)


def test_choose_gate_follows_its_rule():
    table = [gate_row(-1, 0, .79, .9, 100), gate_row(-1, .5, .81, .4, 50), gate_row(-.5, .5, .9, .4, 40),
             gate_row(-.3, 1, .95, .6, 20), gate_row(-.5, 1, .9, .4, 40)]
    assert wt.choose_gate(table)["gate"] == dict(min_score=-.5, min_margin=1, min_loc_margin=None)   # tie: stricter
    assert wt.choose_gate(table, min_emitted=10)["gate"]["min_score"] == -.3
    assert wt.choose_gate([gate_row(-1, 0, .5, .9, 100), gate_row(-1, 0, None, None, 0)]) is None


def test_split_half_is_fixed_and_balanced():
    ids = [f"asllrp-continuous:{k}" for k in range(2000)]
    halves = [wt.split_half(i) for i in ids]
    assert halves == [wt.split_half(i) for i in ids]
    assert 900 < halves.count("dev") < 1100


def test_truth_seconds_refuses_an_utterance_that_does_not_fit_the_state():
    assert job.truth_seconds([("A", 34, 43, 19, 152)], 134, 30.) == [("A", 15 / 30., 25 / 30.)]
    assert job.truth_seconds([("A", 34, 43, 19, 152)], 133, 30.) is None
    assert job.truth_seconds([("A", 10, 43, 19, 152)], 134, 30.) is None


# ---- utilities --------------------------------------------------------------------------------------------------------

def test_duration_stats_cores_gaps_and_join_share():
    recs = [record(word="dog", start_frame=0, end_frame=11), record(word="cat", label="CAT", start_frame=18, end_frame=29),
            record(word="dog", clip_id="clip-2", start_frame=5, end_frame=10)]
    rows = {(r["clip_id"], r["word"]): r for r in wt.neighbour_gaps(recs)}
    assert rows[("clip-1", "dog")]["core_seconds"] == .5 and rows[("clip-1", "dog")]["gap_after"] == 6 / 24
    assert rows[("clip-1", "cat")]["gap_before"] == 6 / 24 and rows[("clip-1", "cat")]["gap_after"] is None
    st = wt.duration_stats(recs, {"dog": 1.}, min_n=2)
    assert set(st["words"]) == {"dog"} and st["words"]["dog"]["core"]["median"] == pytest.approx((.5 + .25) / 2)
    assert st["words"]["dog"]["in_context_core_over_isolated_clip"] == pytest.approx(.375)
    assert st["overall"]["join_share"]["median"] == pytest.approx(.25 / .75, abs=1e-4)


def test_exemplars_spread_over_signers_and_never_from_evaluation_signers():
    recs = [record(clip_id=f"a{k}", signer="c02", score=-k / 10) for k in range(6)] + \
           [record(clip_id=f"b{k}", signer="c04", score=-.05 - k / 10) for k in range(2)] + \
           [record(clip_id=f"y{k}", corpus=wb.YOUTUBE, path="one-camera", signer="yt:UC9", score=-2.) for k in range(1)]
    ix = wt.exemplar_index(recs, per_word=5)["dog"]
    assert [r["clip_id"] for r in ix] == ["a0", "b0", "y0", "a1", "b1"]
    assert "a0" not in [r["clip_id"] for r in wt.exemplar_index(recs, exclude_clips=["a0"])["dog"]]
    with pytest.raises(wb.SignerRefused):
        wt.exemplar_index(recs + [dict(record(), signer="c03")])
    with pytest.raises(wb.SignerRefused):
        wt.exemplar_index([record()], exclude_signers={"c02"})


def bank_state(seed, frames):
    return full_state(seed, frames=frames, offset=float(seed))


def test_bank_material_renders_through_the_compositions_own_path():
    clips = {"a": bank_state(1, 40), "b": bank_state(2, 33)}
    ex = {"cut": [record(word="cut", clip_id="a", start_frame=10, end_frame=21)],
          "go": [record(word="go", clip_id="b", start_frame=5, end_frame=14)]}
    job_ = dict(words=["cut", "go"], weights=[.5, .3], targets=[.2, .2], durations=[None, None])
    m = wt.bank_material(job_, ex, lambda rec: clips[rec["clip_id"]])
    assert [(p["lo"], p["hi"]) for p in m["pieces"]] == [(0, 11), (0, 9)]
    assert [len(p["state"].timestamps) for p in m["pieces"]] == [12, 10]
    state, plan = r2.render_form(m, job_, 1.4, {"timing": TIMING}, timing="sign-fitted")
    assert len(state.timestamps) == plan["frames"]
    # the same pieces given as an oracle's material (whole clips, windows on them) render to the same sentence
    oracle_pieces = [dict(state=comp.take_frames(clips["a"], np.arange(10, 22)), lo=0, hi=11),
                     dict(state=comp.take_frames(clips["b"], np.arange(5, 15)), lo=0, hi=9)]
    oracle = dict(mode="oracle_stage2", parts=comp.parts_from_pieces(oracle_pieces), pieces=oracle_pieces, segments=[])
    s2, p2 = r2.render_form(oracle, job_, 1.4, {"timing": TIMING}, timing="sign-fitted")
    assert p2 == plan
    for name, ch in state.channels.items():
        assert np.array_equal(ch.values, s2.channels[name].values) and np.array_equal(ch.valid, s2.channels[name].valid)
    with_context = wt.bank_material(job_, ex, lambda rec: clips[rec["clip_id"]], context_frames=3)
    assert [(p["lo"], p["hi"]) for p in with_context["pieces"]] == [(3, 14), (3, 12)]
    with pytest.raises(KeyError):
        wt.bank_material(dict(job_, words=["cut", "sun"]), ex, lambda rec: clips[rec["clip_id"]])
    with pytest.raises(ValueError):
        wt.bank_material(job_, dict(ex, cut=[record(word="cut", clip_id="a", start_frame=10, end_frame=40)]),
                         lambda rec: clips[rec["clip_id"]])
    assert wt.bank_coverage(["cut", "sun"], ex) == dict(words=2, covered=1, missing=["sun"], complete=False)


# ---- the plan's hygiene -------------------------------------------------------------------------------------------------

def h2s(sign, signer, partition="train", text="The dog runs home."):
    return dict(corpus=wb.H2S_TWO_VIEW, partition=partition, signer_component=signer, sign=sign, text=text,
                continuous=dict(state_key=f"states/{sign}.npz", state_sha256=SHA))


def test_the_plan_takes_c02_c04_train_only_and_refuses_a_val_signer_in_train():
    m = dict(records=[h2s("x1", "c02"), h2s("x2", "c04"), h2s("v1", "c01", "val"), h2s("v3", "c03", "val"),
                      h2s("t0", "c00", "test"), h2s("h", None, "heldout_official")])
    assert [r["sign"] for r in job.how2sign_records(m)] == ["x1", "x2"]
    for bad in ("c01", "c03", "c05", "c00", None):
        with pytest.raises(wb.SignerRefused):
            job.how2sign_records(dict(records=m["records"] + [h2s("leak", bad)]))


def test_build_items_candidates_and_the_null_control():
    vocab = {"dog": 1., "run": 1., "house": 1., "blue": 1.}
    labels = ["DOG", "RUN", "HOUSE", "BLUE"]
    tv = dict(two_view=dict(state_key="tv", state_sha256=SHA))
    rows = [(h2s("x1", "c02", text="The dog runs."), "k1", SHA, "c02", tv),
            (h2s("x2", "c02", text="A blue house, a dog."), "k2", SHA, "c02", tv),
            (h2s("x3", "c02", text="Nothing here."), "k3", SHA, "c02", tv)]
    items, counts = job.build_items({wb.H2S_MONOCULAR: rows}, vocab, labels)
    assert [it["clip_id"] for it in items] == ["x1", "x2"] and counts[f"{wb.H2S_MONOCULAR}:no_candidate"] == 1
    assert items[0]["candidates"] == [["dog", "DOG"], ["run", "RUN"]] and items[0]["two_view"] == tv["two_view"]
    assert items[0]["null_candidates"] == [["blue", "BLUE"], ["house", "HOUSE"]]     # x2's words that x1 lacks
    assert items[1]["null_candidates"] == [["run", "RUN"]]
    with pytest.raises(wb.SignerRefused):
        job.build_items({wb.H2S_MONOCULAR: [(h2s("x", "c05"), "k", SHA, "c05")]}, vocab, labels)
    with pytest.raises(SystemExit):                    # two-camera states are never spotted
        job.build_items({wb.H2S_TWO_VIEW: rows[:1]}, vocab, labels)


def test_youtube_subset_is_fixed_and_capped_per_channel():
    recs = [dict(corpus=wb.YOUTUBE, partition="train", sign=f"y{c}-{k}", text="dog", source=dict(channel_id=f"C{c}"),
                 continuous=dict(state_key="s", state_sha256=SHA)) for c in range(5) for k in range(10)]
    recs.append(dict(recs[0], partition="monitor", sign="mon"))
    a = job.youtube_records(dict(records=recs), 12, 3)
    assert a == job.youtube_records(dict(records=list(reversed(recs))), 12, 3)
    assert len(a) == 12 and max(collections_count(a).values()) <= 3 and "mon" not in [r["sign"] for r in a]


def collections_count(rs):
    import collections
    return collections.Counter(r["source"]["channel_id"] for r in rs)


# ---- the pod script: run and merge on a local store, stub selector --------------------------------------------------------

def sourced(state, sha):
    """``state`` with its body channel naming ``sha`` as its source (as the triangulation writes it)."""
    return replace(state, channels=dict(state.channels, body=replace(state.channels["body"], source_sha256=sha)))


def clocked(state, fps, t0=0.):
    n = len(state.timestamps)
    return replace(state, timestamps=t0 + np.arange(n, dtype=np.float64) / fps)


SPOT_CALLS = []


@pytest.fixture
def local_bank(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "store")

    def put(name, st):
        p = tmp_path / f"{name}.npz"
        sha = st.save(p)
        store.put(f"states/{name}.npz", p.read_bytes())
        return f"states/{name}.npz", sha
    mono = clocked(full_state(0, frames=90, offset=0.), 30., t0=1.25)            # a 30 fps one-camera clip
    items = []
    mk, ms = put("mono", mono)
    tk, ts = put("two", sourced(job.cut(mono, 10, 70), ms))                    # its two-camera slice (same clock)
    items.append(dict(index=0, corpus=wb.H2S_MONOCULAR, path="one-camera", clip_id="clip0", signer="c02", state_key=mk,
                      state_sha256=ms, two_view=dict(state_key=tk, state_sha256=ts)))
    yk, ys = put("yt", full_state(2, frames=72, offset=2.))
    items.append(dict(index=1, corpus=wb.YOUTUBE, path="one-camera", clip_id="clip1", signer="yt:UC1", state_key=yk,
                      state_sha256=ys))
    for it in items:
        it.update(caption="The cat and the dog.", candidates=[["cat", "CAT"], ["dog", "DOG"]],
                  null_candidates=[["house", "HOUSE"]])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(items=items)))
    SPOT_CALLS.clear()

    def fake_logp(model, state, spans, device="cpu", batch=512):
        SPOT_CALLS.append(len(state.timestamps))
        return planted_logp(spans, [(LABELS.index("DOG"), 6, 17), (LABELS.index("CAT"), 30, 41)])
    monkeypatch.setattr(job, "load_selector", lambda store, device="cpu", **kw: (None, list(LABELS)))
    monkeypatch.setattr(job, "window_logp", fake_logp)
    return store, plan, tmp_path


def test_run_and_merge_write_a_checked_bank_and_a_verdict_last(local_bank):
    store, plan, tmp = local_bank
    out = tmp / "out"
    common = ["--store", f"dir:{tmp / 'store'}"]
    for s in range(2):
        assert job.main(common + ["run", "--plan", str(plan), "--shard", str(s), "--shards", "2", "--out-dir", str(out),
                                  "--gate=-1.5,0", "--workers", "2"]) == 0
    assert job.main(common + ["run", "--plan", str(plan), "--shard", "0", "--shards", "2", "--out-dir", str(out),
                              "--gate=-1.5,0"]) == 0                       # a finished shard is skipped
    assert job.main(common + ["merge", "--plan", str(plan), "--out-dir", str(out), "--dest", str(tmp / "final"),
                              "--shards", "2"]) == 0
    recs = [json.loads(x) for x in (tmp / "final" / "bank.jsonl").read_text().splitlines()]
    assert wb.check_bank(recs)["clips"] == 3
    by = {(r["corpus"], r["word"]): r for r in recs}
    assert set(by) == {(wb.H2S_MONOCULAR, "cat"), (wb.H2S_MONOCULAR, "dog"), (wb.YOUTUBE, "cat"), (wb.YOUTUBE, "dog"),
                       (wb.H2S_TWO_VIEW, "cat")}                              # dog lies before the slice: dropped
    carried, source = by[(wb.H2S_TWO_VIEW, "cat")], by[(wb.H2S_MONOCULAR, "cat")]
    assert carried["path"] == "two-camera" and carried["spotted_on"] == wb.H2S_MONOCULAR
    assert carried["start_frame"] == source["start_frame"] - 8 and carried["end_frame"] == source["end_frame"] - 8
    assert carried["score"] == source["score"] and carried["state_sha256"] != source["state_sha256"]
    assert sorted(SPOT_CALLS) == [72, 72]                                     # one read per spotted clip; never the two-camera state (48 frames)
    index = json.loads((tmp / "final" / "index.json").read_text())
    assert index["by_corpus"][wb.YOUTUBE]["null_emitted_per_candidate"] == 0.
    assert index["by_corpus"][wb.H2S_TWO_VIEW]["records"] == 1
    assert index["settings"]["gate"] == dict(min_score=-1.5, min_margin=0., min_loc_margin=None, length_penalty=0.)
    with pytest.raises(SystemExit):                                         # merged once
        job.main(common + ["merge", "--plan", str(plan), "--out-dir", str(out), "--dest", str(tmp / "final"),
                           "--shards", "2"])
    assert job.main(common + ["upload", "--out-dir", str(tmp / "final"), "--prefix", "wb"]) == 0
    assert store.exists("wb/verdict.json")
    with pytest.raises(SystemExit):                                         # write-once
        job.main(common + ["upload", "--out-dir", str(tmp / "final"), "--prefix", "wb"])


def test_run_refuses_a_plan_item_from_a_val_signer_and_a_missing_gate(local_bank):
    store, plan, tmp = local_bank
    data = json.loads(plan.read_text())
    data["items"][0]["signer"] = "c03"
    plan.write_text(json.dumps(data))
    common = ["--store", f"dir:{tmp / 'store'}"]
    with pytest.raises(wb.SignerRefused):
        job.main(common + ["run", "--plan", str(plan), "--shard", "0", "--shards", "1", "--out-dir", str(tmp / "o"),
                           "--gate=-1.5,0"])
    with pytest.raises(SystemExit):
        job.main(common + ["run", "--plan", str(plan), "--shard", "0", "--shards", "1", "--out-dir", str(tmp / "o2")])


def test_merge_refuses_missing_or_tampered_shards(local_bank):
    store, plan, tmp = local_bank
    out = tmp / "out"
    common = ["--store", f"dir:{tmp / 'store'}"]
    job.main(common + ["run", "--plan", str(plan), "--shard", "0", "--shards", "2", "--out-dir", str(out), "--gate=-1.5,0"])
    with pytest.raises(SystemExit):
        job.main(common + ["merge", "--plan", str(plan), "--out-dir", str(out), "--shards", "2"])
    job.main(common + ["run", "--plan", str(plan), "--shard", "1", "--shards", "2", "--out-dir", str(out), "--gate=-1.5,0"])
    body = (out / "shard-000-of-002.jsonl").read_text()
    (out / "shard-000-of-002.jsonl").write_text(body.replace('"c02"', '"c03"'))
    with pytest.raises(SystemExit):
        job.main(common + ["merge", "--plan", str(plan), "--out-dir", str(out), "--shards", "2"])


def test_gate_files_are_pinned_to_the_declared_rule_and_a_valid_bank(tmp_path):
    f = tmp_path / "g.json"
    good = dict(rule_sha256=wt.DECLARED_RULE_SHA256, chosen=dict(gate=dict(min_score=-1., min_margin=.5,
                min_loc_margin=None, length_penalty=1.)), report=dict(recall=.1), verdict=dict(void=False))
    ns = lambda **kw: type("A", (), dict(dict(gate=None, gate_file=None, gate_sha256=None), **kw))   # noqa: E731

    def read(d):
        f.write_text(json.dumps(d))
        return job.gate_of(ns(gate_file=str(f), gate_sha256=job.sha256(f.read_bytes())))[0]
    assert read(good) == wb.Gate(-1., .5, length_penalty=1.)
    with pytest.raises(SystemExit):
        job.gate_of(ns(gate_file=str(f), gate_sha256="0" * 64))
    for bad in (dict(good, chosen=None), dict(good, report=None), dict(good, verdict=dict(void=True)),
                dict(good, verdict=None), dict(good, rule_sha256="0" * 64)):
        with pytest.raises(SystemExit):
            read(bad)


def test_the_rule_file_is_the_declared_one():
    assert job.sha256((ROOT / job.RULE_FILE).read_bytes()) == wt.DECLARED_RULE_SHA256


def test_the_declared_choice_and_the_void_verdict():
    def row(score, recall, centre, ratio, emitted=50, lp=0.):
        return dict(gate=dict(min_score=score, min_margin=0., min_loc_margin=None, length_penalty=lp), recall=recall,
                    precision_centre=centre, control_ratio=ratio, emitted=emitted)
    table = [row(-1, .30, .79, .1), row(-1.5, .25, .85, .21), row(-.5, .2, .81, .2), row(-.3, .2, .81, .1),
             row(-2, .4, .9, .1, emitted=29), row(-3, .5, .9, None)]
    assert wt.choose_declared(table)["gate"]["min_score"] == -.3               # tie on recall and centre: stricter
    assert wt.choose_declared([row(-1, .3, .79, .1)]) is None
    assert wt.void_verdict(dict(precision_centre=.75, control_ratio=.25)) == dict(void=False, reasons=[])
    assert wt.void_verdict(dict(precision_centre=.7499, control_ratio=.1))["void"]
    assert wt.void_verdict(dict(precision_centre=.9, control_ratio=.2501))["void"]
    assert wt.void_verdict(dict(precision_centre=.9, control_ratio=None))["void"]
    r = wt.rates(dict(emitted=10, candidates=100), dict(emitted=1, candidates=50))
    assert r == dict(own_rate=.1, control_rate=.02, control_ratio=pytest.approx(.2))
    assert wt.rates(dict(emitted=0, candidates=10), dict(emitted=0, candidates=10))["control_ratio"] is None


# ---- two-camera spans from one-camera spotting ------------------------------------------------------------------------

def test_slices_and_carried_spans_keep_the_clock():
    from signtranslator.pose.resample import resample_motion
    mono = clocked(full_state(0, frames=150, offset=0.), 30., t0=3.)
    two = job.cut(mono, 17, 121)
    assert wb.slice_start(mono.timestamps, two.timestamps) == 17
    m24, t24 = resample_motion(mono, 24.), resample_motion(two, 24.)
    hits = 0
    for lo in range(0, len(m24.timestamps) - 6, 3):
        span = wb.carry_span(lo, lo + 5, fps=24., mono_t0=m24.timestamps[0], two_t0=t24.timestamps[0],
                             two_frames=len(t24.timestamps))
        a, b = m24.timestamps[lo], m24.timestamps[lo + 5]
        if a < two.timestamps[0] - 1e-9 or b > t24.timestamps[-1] + 1e-9:
            assert span is None or (span[0] >= 0 and span[1] < len(t24.timestamps))
            continue
        hits += 1
        assert span is not None and span[1] - span[0] == 5
        assert abs(t24.timestamps[span[0]] - a) <= .5 / 24 + 1e-9 and abs(t24.timestamps[span[1]] - b) <= .5 / 24 + 1e-9
    assert hits > 10


def test_misaligned_or_mismatched_paths_are_refused():
    mono = clocked(full_state(0, frames=90, offset=0.), 30.)
    two = sourced(job.cut(mono, 10, 70), SHA)
    shifted = replace(two, timestamps=two.timestamps + .005)
    with pytest.raises(wb.AlignmentRefused):
        wb.slice_start(mono.timestamps, shifted.timestamps)
    with pytest.raises(wb.AlignmentRefused):
        wb.slice_start(mono.timestamps[:40], two.timestamps)                     # runs past the one-camera clip
    gappy = replace(two, timestamps=mono.timestamps[np.r_[10:30, 31:71]].copy())
    with pytest.raises(wb.AlignmentRefused):
        wb.slice_start(mono.timestamps, gappy.timestamps)
    with pytest.raises(wb.AlignmentRefused):
        wb.check_rates(24., 30.)
    wb.check_rates(24., 24.1)
    # the run's own check: a two-camera clip on another rate, or not a slice, never yields records
    from signtranslator.pose.resample import resample_motion
    c = wb.Candidate("cat", "CAT", 10, 20, -.1, 1., 1.)
    item = dict(clip_id="x", signer="c02", caption="cat", state_sha256=SHA, two_view=dict(state_sha256="b" * 64))
    m24 = resample_motion(mono, 24.)
    recs, dropped = job.carry_two_view(item, m24, mono.timestamps, resample_motion(two, 24.), two.timestamps, [c])
    assert len(recs) + dropped == 1
    with pytest.raises(wb.AlignmentRefused):
        job.carry_two_view(item, m24, mono.timestamps, resample_motion(shifted, 24.), shifted.timestamps, [c])
    with pytest.raises(wb.AlignmentRefused):
        job.carry_two_view(item, m24, mono.timestamps, two, two.timestamps, [c])     # not resampled: 30 fps
    with pytest.raises(wb.AlignmentRefused):                                   # triangulated from another state
        job.carry_two_view(dict(item, state_sha256="c" * 64), m24, mono.timestamps, resample_motion(two, 24.),
                           two.timestamps, [c])
    with pytest.raises(wb.AlignmentRefused):                                   # the two-camera clip names another source
        job.carry_two_view(item, m24, mono.timestamps, resample_motion(sourced(two, "d" * 64), 24.), two.timestamps, [c])
    # a two-camera clip resampled to 25 fps whose length its clock also allows at 24: only the rate check refuses it
    short = sourced(job.cut(mono, 10, 30), SHA)
    at25 = resample_motion(short, 25.)
    expect24 = int(np.floor((short.timestamps[-1] - short.timestamps[0]) * 24 + 1e-6)) + 1
    assert abs(len(at25.timestamps) - expect24) <= 1
    with pytest.raises(wb.AlignmentRefused, match="fps"):
        job.carry_two_view(item, m24, mono.timestamps, at25, short.timestamps, [c])
    other = clocked(full_state(0, frames=60, offset=0.), 25., t0=float(mono.timestamps[10]))
    with pytest.raises(wb.AlignmentRefused):
        job.carry_two_view(item, m24, mono.timestamps, resample_motion(other, 24.), other.timestamps, [c])


# ---- durations from gloss timings -----------------------------------------------------------------------------------

def test_gloss_timing_stats_cores_gaps_and_vocabulary_labels():
    utts = [dict(fps=30., signs=[("DOG", "DOG", 0, 8), ("ns-fs-ANN", None, 14, 20), ("DOG", "DOG", 25, 30)]),
            dict(fps=60., signs=[("DOG", "DOG", 10, 27), ("CAT", "CAT", 20, 40)])]
    st = wt.gloss_timing_stats(utts, label_entries={"DOG": ["dog", "dogs"]}, isolated_seconds={"dog": 1., "dogs": .8},
                               min_n=2)
    dog = st["labels"]["DOG"]
    assert dog["n"] == 3 and dog["core"]["median"] == pytest.approx(.3)              # 9/30, 6/30, 18/60
    assert dog["gap_after"]["n"] == 2 and dog["gap_before"]["n"] == 1
    assert dog["entries"] == ["dog", "dogs"] and dog["in_context_core_over_isolated_clip"] == pytest.approx(.3 / .9, abs=1e-3)
    assert "CAT" not in st["labels"] and "DOG" in st["glosses"] and "ns-fs-ANN" not in st["glosses"]
    o = st["overall"]
    assert o["signs"] == 5 and o["overlapping_pairs"] == 1 and o["gap"]["n"] == 3   # 5/30, 4/30, -8/60
    with pytest.raises(ValueError):
        wt.gloss_timing_stats([dict(fps=2., signs=[])])
    with pytest.raises(ValueError):
        wt.gloss_timing_stats([dict(fps=30., signs=[("A", None, 5, 4)])])


def test_label_entries_follow_the_selectors_rule():
    vocab = ["dog", "thank you", "i", "a lot", "cat"]
    assert wt.label_entries(vocab, {"DOG", "THANK YOU", "I", "ALOT"}) == {"ALOT": ["a lot"], "DOG": ["dog"],
                                                                          "THANK YOU": ["thank you"]}


def test_the_code_digest_covers_the_job_script():
    d = job.code_digest()
    assert len(d) == 64 and "runpod/fleet/word_bank.sh" in job.CODE_FILES
    text = (ROOT / "runpod/fleet/word_bank.sh").read_text()
    assert "EXPECT_CODE_SHA" in text and "NVIDIA L40S" in text and "partial/" in text and "verdict.json" in text


def test_the_gathered_window_batch_reads_exactly_like_cut_states():
    import torch
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.generation.sign_recognizer import SignRecognizer, SignRecognizerConfig
    from tests.test_generation_text_to_motion import config as motion_config, state
    torch.manual_seed(0)
    st = state(3, 50)
    model = SignRecognizer(SignRecognizerConfig(motion_config([st]), 7, d_model=32, heads=4, layers=1, feedforward=64,
                                                dropout=0.)).eval()
    spans = wb.window_spans(50, wb.WindowGrid(core_seconds=(.25, .5, 3.), hop_frames=3))
    fast = job.window_logp(model, st, spans, batch=7)
    with torch.no_grad():
        slow = torch.log_softmax(model(collate_multichannel([job.cut(st, int(a), int(b)) for a, b in spans[:, 2:4]])), 1)
    assert fast.shape == (len(spans), 7) and np.allclose(fast, slow.numpy(), atol=1e-5)
    full = collate_multichannel([st])
    b = job.window_batch(full, spans[:4])
    ref = collate_multichannel([job.cut(st, int(x), int(y)) for x, y in spans[:4, 2:4]])
    for name, ch in ref.channels.items():
        for f in ("values", "valid", "observed", "confidence"):
            assert torch.equal(getattr(b.channels[name], f), getattr(ch, f)), (name, f)
    assert torch.equal(b.frame_valid, ref.frame_valid) and torch.equal(b.lengths, ref.lengths)
    with pytest.raises(ValueError):
        job.window_batch(full, np.array([[0, 1, 0, 51]]))


def test_the_length_penalty_prefers_the_short_window_and_keeps_the_raw_score():
    spans = np.array([[10, 15, 8, 18], [6, 21, 4, 24], [40, 45, 38, 48]])
    score = np.array([-.6, -.3, -2.])
    margin = np.zeros(3)
    plain = wb.word_candidates("dog", "DOG", spans, score, margin, wb.Gate(-1., -1.), keep=1)
    short = wb.word_candidates("dog", "DOG", spans, score, margin, wb.Gate(-1., -1., length_penalty=1.), keep=1)
    assert (plain[0].lo, plain[0].hi) == (6, 21) and plain[0].rank is None
    assert (short[0].lo, short[0].hi) == (10, 15) and short[0].score == -.6
    assert short[0].value == pytest.approx(-.6)                      # the shortest core is not penalised
    longer = wb.word_candidates("dog", "DOG", spans, score, margin, wb.Gate(-1., -1., length_penalty=.1), keep=1)
    assert (longer[0].lo, longer[0].hi) == (6, 21) and longer[0].value == pytest.approx(-.3 - .1 * np.log2(16 / 6))
    g = wb.Gate(-1., 0., .5, 1.)
    assert wb.Gate.from_dict(g.to_dict()) == g and wb.Gate.from_dict(dict(min_score=-1, min_margin=0)) == wb.Gate(-1., 0.)


def test_centre_hits_are_reported_beside_iou():
    rows = wt.score_clip([("A", 0., .5)], [("A", .3, .4)], ["A"])
    assert not rows[0]["correct"] and rows[0]["centre_hit"]
    s = wt.summarise([rows], boot=0)
    assert s["precision"] == 0. and s["precision_centre"] == 1.


# ---- review fixes ---------------------------------------------------------------------------------------------------

def test_wilson_interval_for_centre_containment():
    assert wt.wilson(372, 485) == [.7274, .8024]                    # the report half's 372 / 485: lower bound < 0.75
    assert wt.wilson(0, 0) is None and wt.wilson(5, 5)[1] == 1. and wt.wilson(0, 5)[0] == 0.
    rows = [wt.score_clip([("A", 0., .5)], [("A", .3, .4)], ["A"]), wt.score_clip([("A", 0., .1)], [("A", .3, .4)], ["A"])]
    s = wt.summarise(rows, boot=0)
    assert s["centre_hits"] == 1 and s["precision_centre"] == .5 and s["precision_centre_ci95"] == wt.wilson(1, 2)


def test_centre_hit_boundaries_have_no_tolerance():
    def hit(a, b):
        return wt.score_clip([("A", a, b)], [("A", 1., 2.)], ["A"])[0]["centre_hit"]
    assert hit(1.5, 1.6) and hit(1.4, 1.5 + 1e-12)                  # the centre 1.5 on the start, inside the end
    assert not hit(1.4, 1.5) and not hit(1.5 + 1e-9, 2.)            # half-open: an end on the centre misses


def verdict_counts(h2s_own, h2s_ctl, yt_own, yt_ctl):
    c = {}
    for corpus, (rec, cand), (ne, nc) in ((wb.H2S_MONOCULAR, h2s_own, h2s_ctl), (wb.YOUTUBE, yt_own, yt_ctl)):
        c.update({f"{corpus}:records": rec, f"{corpus}:candidates": cand, f"{corpus}:null_emitted": ne,
                  f"{corpus}:null_candidates": nc, f"{corpus}:clips": 10})
    return c


def test_corpus_verdicts_follow_the_amendment():
    v = wt.corpus_verdicts(verdict_counts((25, 100), (25, 400), (10, 100), (3, 100)))
    assert v["how2sign"]["control_ratio"] == pytest.approx(.25) and not v["how2sign"]["void"]       # exactly 1/4: kept
    assert v["youtube"]["control_ratio"] == pytest.approx(.3) and v["youtube"]["void"]
    assert set(v["how2sign"]["excludes"]) == {wb.H2S_MONOCULAR, wb.H2S_TWO_VIEW}
    v = wt.corpus_verdicts(verdict_counts((0, 100), (0, 100), (10, 100), (0, 100)))
    assert v["how2sign"]["void"] and v["how2sign"]["control_ratio"] is None and not v["youtube"]["void"]
    v = wt.corpus_verdicts({})
    assert v["how2sign"]["absent"] and v["how2sign"]["void"] and v["youtube"]["void"]


def test_the_amendment_file_is_pinned():
    assert job.sha256((ROOT / job.BANK_RULE_FILE).read_bytes()) == wt.BANK_RULE_SHA256


@pytest.mark.parametrize("void", ["how2sign", "youtube", "both", "none"])
def test_merge_voids_corpora_by_their_own_control(local_bank, monkeypatch, void):
    store, plan, tmp = local_bank
    out = tmp / "out"
    common = ["--store", f"dir:{tmp / 'store'}"]
    real = wt.corpus_verdicts

    def forced(counts, **kw):
        v = real(counts, **kw)
        for g in v:
            v[g]["void"] = void in (g, "both")
        return v
    monkeypatch.setattr(wt, "corpus_verdicts", forced)
    job.main(common + ["run", "--plan", str(plan), "--shard", "0", "--shards", "1", "--out-dir", str(out), "--gate=-1.5,0"])
    job.main(common + ["merge", "--plan", str(plan), "--out-dir", str(out), "--dest", str(tmp / "f"), "--shards", "1"])
    recs = [json.loads(x) for x in (tmp / "f" / "bank.jsonl").read_text().splitlines()]
    corpora = {r["corpus"] for r in recs}
    verdict = json.loads((tmp / "f" / "verdict.json").read_text())
    assert verdict["bank_rule_sha256"] == wt.BANK_RULE_SHA256
    if void == "both":
        assert recs == [] and verdict["complete"] is False and verdict["void"] is True
    else:
        assert verdict["complete"] is True and verdict["void"] is False
        if void == "how2sign":
            assert corpora == {wb.YOUTUBE}
        elif void == "youtube":
            assert corpora == {wb.H2S_MONOCULAR, wb.H2S_TWO_VIEW}
        else:
            assert corpora == {wb.H2S_MONOCULAR, wb.H2S_TWO_VIEW, wb.YOUTUBE}
    index = json.loads((tmp / "f" / "index.json").read_text())
    assert set(index["corpus_verdicts"]) == {"how2sign", "youtube"}


def test_merge_refuses_without_the_declared_amendment(local_bank, monkeypatch):
    store, plan, tmp = local_bank
    monkeypatch.setattr(wt, "BANK_RULE_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        job.main(["--store", f"dir:{tmp / 'store'}", "merge", "--plan", str(plan), "--out-dir", str(tmp), "--shards", "1"])


def test_evaluation_texts_are_dropped_and_counted():
    vocab = {"dog": 1., "run": 1.}
    rows = [(h2s("x1", "c02", text="The dog runs!"), "k1", SHA, "c02"), (h2s("x2", "c02", text="A dog."), "k2", SHA, "c02")]
    import scripts.round20_lib as lib
    items, counts = job.build_items({wb.H2S_MONOCULAR: rows}, vocab, ["DOG", "RUN"],
                                    excluded_texts={lib.text_key("the DOG runs")})
    assert [it["clip_id"] for it in items] == ["x2"] and counts[f"{wb.H2S_MONOCULAR}:dropped_evaluation_text"] == 1


def test_exemplars_exclude_evaluation_captions_and_count():
    recs = [record(clip_id="a", caption_sha="1" * 64), record(clip_id="b"), record(clip_id="c", score=-9.)]
    counts = {}
    ix = wt.exemplar_index(recs, exclude_caption_shas={"1" * 64}, exclude_clips={"b"}, min_score=-5., counts=counts)
    assert ix == {} and counts == dict(excluded_clip=1, excluded_caption=1, below_score=1)


def test_control_candidates_drop_own_labels():
    caps = [[("dog", "DOG"), ("run", "RUN")], [("dog", "DOG"), ("cat", "CAT")], [("sun", "SUN")]]
    assert wb.control_candidates(caps, 0) == [("cat", "CAT")]
    assert wb.control_candidates(caps, 2) == [("dog", "DOG"), ("run", "RUN")]
    assert wb.control_candidates(caps[:1], 0) == []


def test_youtube_draw_takes_only_train_records():
    recs = [dict(corpus=wb.YOUTUBE, partition=p, sign=f"{p}{k}", text="dog", source=dict(channel_id=f"C{p}"),
                 continuous=dict(state_key="s", state_sha256=SHA)) for p in ("monitor", "val", "test") for k in range(3)]
    recs.append(dict(recs[0], corpus=wb.H2S_TWO_VIEW, partition="train", sign="h"))
    assert job.youtube_records(dict(records=recs), 10, 10) == []
    ok = dict(recs[0], partition="train", sign="t")
    assert [r["sign"] for r in job.youtube_records(dict(records=recs + [ok]), 10, 10)] == ["t"]


def test_bank_material_trims_to_the_centre_and_the_label_core():
    clips = {"a": bank_state(1, 60)}
    ex = {"cut": [record(word="cut", label="CUT", clip_id="a", start_frame=10, end_frame=29)]}
    job_ = dict(words=["cut"])
    m = wt.bank_material(job_, ex, lambda rec: clips[rec["clip_id"]], core_seconds={"CUT": .25})
    p = m["pieces"][0]
    assert (p["lo"], p["hi"]) == (0, 5) and len(p["state"].timestamps) == 6 and m["segments"][0]["reason"] == "bank_centre"
    assert m["segments"][0]["lo"] == 0
    edge = {"cut": [record(word="cut", label="CUT", clip_id="a", start_frame=57, end_frame=59)]}
    q = wt.bank_material(job_, edge, lambda rec: clips[rec["clip_id"]], core_seconds={"CUT": 1.})["pieces"][0]
    assert q["hi"] - q["lo"] + 1 == 24 and len(q["state"].timestamps) == 24      # kept inside the clip
    keep = wt.bank_material(job_, ex, lambda rec: clips[rec["clip_id"]], core_seconds={"DOG": .25})["pieces"][0]
    assert (keep["lo"], keep["hi"]) == (0, 19)


def fake_asllrp_store(tmp_path, monkeypatch, *, ben_partition="test"):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "asllrp")
    recs = []
    for k, (src, part) in enumerate([("Cory_2013-1-1_sc1", "train"), ("Jonathan_2013-1-1_sc1", "val"),
                                     ("4-Ben-Deaf-Speech", ben_partition)]):
        recs.append(dict(sign=f"asllrp-continuous:{k}", partition=part, source=dict(source=src, utterance_video=f"{k}.mp4"),
                         continuous=dict(state_key=f"states/{k}.npz", state_sha256=SHA, seconds=1.)))
    raw = json.dumps(dict(records=recs)).encode()
    store.put("m.json", raw)
    monkeypatch.setattr(job, "ASLLRP_MANIFEST", ("m.json", job.sha256(raw)))
    header = ("Main entry gloss label,Start frame of the sign video,End frame of the sign video,"
              "Start frame of the containing utterance,End frame of the containing utterance,Utterance video filename,Hidden")
    lines = [header] + [f"DOG,{u0 + 2},{u0 + 9},{u0},{u0 + 30},{k}.mp4,F" for k, u0 in ((0, 0), (1, 100), (2, 200))]
    store.put("s.csv", "\n".join(lines).encode())
    store.put("p.json", json.dumps(dict(pairs=[dict(utterance_video=f"{k}.mp4", english="the dog", partition=p)
                                               for k, p in ((0, "train"), (1, "val"), (2, "test"))])).encode())
    store.put("g.json", json.dumps(dict(mapping={"DOG": dict(method="exact", candidates=["DOG"])})).encode())
    monkeypatch.setattr(job, "ASLLRP_CSV", "s.csv")
    monkeypatch.setattr(job, "ASLLRP_PAIRS", "p.json")
    monkeypatch.setattr(job, "GLOSS_MAP", "g.json")
    return store


@pytest.mark.parametrize("reader", ["utterances", "timings"])
def test_asllrp_readers_take_train_and_val_only_and_refuse_ben_anywhere_else(tmp_path, monkeypatch, reader):
    fn = job.asllrp_utterances if reader == "utterances" else job.asllrp_timings
    store = fake_asllrp_store(tmp_path, monkeypatch)
    out, _ = fn(store, ["DOG"])
    assert [u["signer"] for u in out] == ["Cory", "Jonathan"]          # Ben's test record never selected
    if reader == "timings":
        assert out[0]["signs"] == [("DOG", "DOG", 2, 9)] and out[0]["fps"] == 30.
    for part in ("train", "val"):
        with pytest.raises(wb.SignerRefused):
            fn(fake_asllrp_store(tmp_path / part, monkeypatch, ben_partition=part), ["DOG"])


class CheckpointStore:
    def __init__(self, payload):
        self.payload = payload

    def get(self, key):
        if key.endswith("best.json"):
            return json.dumps(dict(checkpoint_key=wb.SELECTOR_CHECKPOINT)).encode()
        if key == wb.SELECTOR_CHECKPOINT:
            return self.payload
        raise KeyError(key)


def test_the_selector_checkpoint_is_held_to_its_pinned_sha(tmp_path):
    with pytest.raises(SystemExit, match="SHA-256"):
        job.load_selector(CheckpointStore(b"not the checkpoint"))
    cache = tmp_path / "c"
    cache.mkdir()
    (cache / "selector.pt").write_bytes(b"stale cache")                 # a wrong cached copy is refetched and refused
    with pytest.raises(SystemExit, match="SHA-256"):
        job.load_selector(CheckpointStore(b"still wrong"), cache=cache)


def fake_tree(root, files):
    for f, text in files.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text(text)


def test_the_code_digest_covers_every_imported_module(tmp_path):
    files = {f: f for f in job.CODE_FILES}
    files.update({"signtranslator/generation/compositional.py": "a", "signtranslator/pose/resample.py": "b",
                  "signtranslator/data/multichannel.py": "c", "signtranslator/generation/sign_recognizer.py": "d",
                  "scripts/round20_lib.py": "e", "pyproject.toml": "f", "configs/x.json": "{}"})
    fake_tree(tmp_path, files)
    base = job.code_digest(tmp_path)
    for f in files:
        (tmp_path / f).write_text(files[f] + " ")
        assert job.code_digest(tmp_path) != base, f
        (tmp_path / f).write_text(files[f])
    assert job.code_digest(tmp_path) == base
    (tmp_path / "scripts/__pycache__").mkdir()
    (tmp_path / "scripts/__pycache__/x.py").write_text("cache")       # caches are not code
    assert job.code_digest(tmp_path) == base
    (tmp_path / "scripts/new.py").write_text("")                      # a new module is code
    assert job.code_digest(tmp_path) != base


def test_the_digest_tree_is_the_tracked_tree():
    git = subprocess.run(["git", "ls-files", *job.CODE_TREE, *job.CODE_TOP], cwd=ROOT, capture_output=True, text=True)
    if git.returncode:
        pytest.skip("not a git checkout")
    tracked = sorted(f for f in git.stdout.split() if Path(f).suffix in job.CODE_SUFFIXES)
    assert job.code_files() == tracked
