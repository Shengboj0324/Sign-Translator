"""Tier A of the DailyMoth news word bank (signtranslator/generation/dm_tier_a.py, scripts/dm_tier_a.py): word bank v1's v3d spotting with
the audited defects fixed (truth tables, short-sign grid, repeats, core crop), its validation scoring, its plan and its join into the
bank's assignment. Mutation-killing cases are marked with the mutant they kill."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data import dm_bank_source as S  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402
from signtranslator.generation import dm_tier_a as T  # noqa: E402
from signtranslator.generation import word_bank as wb  # noqa: E402

TRAIN_EPS = ["2021.1.4", "2021.1.11", "2021.1.18", "2021.3.1", "2021.5.3", "2021.6.7", "2021.9.7", "2021.10.4", "2021.11.1", "2021.12.6"]


# ---- fix 2: the grid -------------------------------------------------------------------------------------------------------------------

def test_short_cores_step_one_frame_and_reach_three_frame_signs():
    spans = T.window_spans(60)
    n = spans[:, 1] - spans[:, 0] + 1
    for m in (3, 4):
        starts = np.sort(spans[n == m, 0])
        assert len(starts) and np.all(np.diff(starts) == 1)                  # every frame (kills a hop-2 mutant)
    long = np.sort(spans[n == 6, 0])
    assert np.all(np.diff(long[:-1]) == 2)
    short = 3 * 24 / (30000 / 1001)                                          # a 3-frame sign at 29.97 fps: 2.4 frames at 24 fps
    assert T.best_iou(short) >= .6 and T.best_iou(4 * 24 / (30000 / 1001)) >= .6
    v1 = wb.window_spans(200)
    lo, hi = v1[:, 0].astype(float), v1[:, 1].astype(float) + 1
    def inter(k):
        return np.clip(np.minimum(hi, 50 + k / 24 + short) - np.maximum(lo, 50 + k / 24), 0, None)
    worst = min(float((inter(k) / ((hi - lo) + short - inter(k))).max()) for k in range(24))
    assert worst < .5                                                        # the audit's ceiling: v1's grid could not pass 0.5
    pad = int(round(T.GRID.pad_seconds * T.FPS))
    assert np.all(spans[:, 2] == np.maximum(spans[:, 0] - pad, 0)) and np.all(spans[:, 3] == np.minimum(spans[:, 1] + 1 + pad, 60))


# ---- fix 3: background margins and repeats ---------------------------------------------------------------------------------------

def peaks_case(frames=48, peaks=((4, 9), (32, 37))):
    spans = T.window_spans(frames)
    score = np.full(len(spans), -10.)
    for a, b in peaks:
        score[(spans[:, 0] == a) & (spans[:, 1] == b)] = -.1
    return spans, score


def test_two_equal_peaks_both_keep_a_location_margin():
    spans, score = peaks_case()
    loc = T.background_margins(spans, score)
    v1 = wb.location_margins(spans, score)
    for a, b in ((4, 9), (32, 37)):
        i = np.flatnonzero((spans[:, 0] == a) & (spans[:, 1] == b))[0]
        assert loc[i] > 5 and v1[i] < 1e-9                                   # v1 gave both genuine peaks a margin of zero


def test_no_disjoint_window_abstains():
    spans = T.window_spans(5)
    loc = T.background_margins(spans, np.zeros(len(spans)))
    whole = np.flatnonzero((spans[:, 0] == 0) & (spans[:, 1] == 4))
    if len(whole):
        assert np.isneginf(loc[whole[0]])                                    # v1 gave +inf
    spans2 = np.array([[0, 9, 0, 10]])
    assert np.isneginf(T.background_margins(spans2, np.array([1.]))[0])


def compact_for(spans, labels_scores: dict, n_labels: int = 3):
    logp = np.full((len(spans), n_labels), -8.)
    for k, sc in labels_scores.items():
        logp[:, k] = sc
    return wb.compact_reads(logp, list(range(n_labels)))


def test_segment_keeps_repeats_and_crops_to_the_core():
    spans, score = peaks_case(peaks=((4, 15), (32, 43)))
    compact = compact_for(spans, {1: score})
    gate = wb.Gate(-1., -1., 1.)
    dur = dict(labels={"VOTE": dict(core=dict(median=.25))})
    out = T.segment(compact, spans, [("vote", "VOTE")], {"VOTE": 1, "X": 0, "Y": 2}, gate, durations=dur)
    spots = out["spots"]
    assert [s.occurrence for s in spots] == [0, 1]                           # the second equal peak is a repeat, not dropped
    for s, (a, b) in zip(spots, ((4, 15), (32, 43))):
        assert (s.win_lo, s.win_hi) == (a, b)
        assert s.hi - s.lo + 1 == 6 and s.lo == a + 3                        # cropped to 0.25 s, centred (core_seconds fix)
    none = T.segment(compact, spans, [("vote", "VOTE")], {"VOTE": 1, "X": 0, "Y": 2}, gate, durations=dur, max_repeats=0)
    assert len(none["spots"]) == 1


def test_repeats_never_overlap_and_only_for_placed_words():
    c = lambda w, lo, hi, v: wb.Candidate(w, w.upper(), lo, hi, v, 1., 1., v)   # noqa: E731
    chosen = [c("vote", 0, 9, 3.)]
    pool = [c("vote", 0, 9, 3.), c("vote", 5, 14, 2.9), c("vote", 20, 29, 2.), c("vote", 40, 49, 1.), c("vote", 60, 69, .5),
            c("law", 30, 35, 9.)]
    got = T.repeats(chosen, pool, max_repeats=2)
    assert [(x.lo, k) for x, k in got] == [(20, 1), (40, 2)]                 # overlap skipped, at most 2, best first; "law" not placed


def test_crop_and_core_frames():
    assert T.crop_to_core(10, 29, 6) == (17, 22)
    assert T.crop_to_core(10, 13, 6) == (10, 13)                            # never longer than the window
    assert T.core_frames_of("VOTE", dict(labels={"VOTE": dict(core=dict(median=.5))})) == 12
    assert T.core_frames_of("NONE", dict(labels={}, overall=dict(core=dict(median=.3)))) == 7
    assert T.core_frames_of("NONE", None) == int(round(T.OVERALL_CORE_SECONDS * 24))
    assert T.core_frames_of("X", dict(labels={"X": dict(core=dict(median=.01))})) == T.MIN_CORE_FRAMES


# ---- fix 1: the truth tables ----------------------------------------------------------------------------------------------------------

def rec(name, coll, video, seconds, source="Cory_2013-6-27_sc107"):
    return dict(sign=name, source=dict(collection=coll, utterance_video=video, source=source),
                continuous=dict(state_key=f"k/{name}", state_sha256="0" * 64, seconds=seconds))


HEAD = {"Main entry gloss label": "", "Start frame of the sign video": "", "End frame of the sign video": "",
        "Start frame of the containing utterance": "", "End frame of the containing utterance": "", "Utterance video filename": "",
        "Source collection": "", "Hidden": ""}


def row(gloss, a, b, u0, u1, video, src, hidden="F", upper=False):
    r = dict(zip(HEAD, (gloss, str(a), str(b), str(u0), str(u1), video, src, hidden)))
    return {k.upper(): v for k, v in r.items()} if upper else r


def signer_of(src):
    import build_asllrp_gloss_manifest as G
    return G.signer(src)


def test_truth_join_reads_both_collections_at_their_rates():
    asl = [row("HOME", 110, 120, 100, 249, "1.mp4", "Cory_2013-6-27_sc107"), row("HOME", 130, 140, 100, 249, "1.mp4", "Cory_2013-6-27_sc107",
                                                                                   hidden="T")]
    rit = [row("FINE", 196, 210, 171, 470, "34676358.mp4", "RIT_P02-s01", upper=True)]         # headers capitalised differently
    tables = {"asllrp-continuous": (asl, 30000 / 1001), "rit-sentences": (rit, 60000 / 1001)}
    recs = [rec("a", "asllrp-continuous", "1.mp4", 149 / (30000 / 1001)), rec("r", "rit-sentences", "34676358.mp4", 299 / (60000 / 1001), "RIT_P02-s01")]
    utts, counts = T.truth_join(recs, tables, lambda g: g, signer_of=signer_of)
    a, r = utts
    assert a["state"] == r["state"] == "annotated" and a["hidden"] == 1
    assert a["truth"] == [("HOME", pytest.approx(10 / (30000 / 1001)), pytest.approx(21 / (30000 / 1001)))]
    assert r["truth"][0][1] == pytest.approx(25 / (60000 / 1001)) and r["truth"][0][2] == pytest.approx(40 / (60000 / 1001))
    no_rit = T.truth_join(recs, {"asllrp-continuous": tables["asllrp-continuous"]}, lambda g: g, signer_of=signer_of)[0]
    assert no_rit[1]["state"] == "no_table" and no_rit[1]["truth"] == []     # v1 scored this as empty truth; now it is not scored


def test_truth_join_states_drift_collisions_and_never_read_rows():
    fps = 30000 / 1001
    asl = [row("HOME", 110, 120, 100, 249, "1.mp4", "Cory_2013-6-27_sc107"),
           row("HOME", 110, 120, 100, 249, "2.mp4", "Cory_2013-6-27_sc107"),
           row("HOME", "x", 120, 100, 249, "3.mp4", "Cory_2013-6-27_sc107"),
           row("HOME", "NOT-A-NUMBER", 1, 1, 1, "9.mp4", "4-Ben-Deaf-Speech")]       # never read: a malformed row of his would raise
    tables = {"asllrp-continuous": (asl, fps)}
    recs = [rec("a", "asllrp-continuous", "1.mp4", 149 * 1.02 / fps), rec("b", "asllrp-continuous", "2.mp4", 149 * 1.2 / fps),
            rec("c", "asllrp-continuous", "3.mp4", 149 / fps), rec("d", "asllrp-continuous", "4.mp4", 149 / fps)]
    utts, counts = T.truth_join(recs, tables, lambda g: g, signer_of=signer_of)
    assert [u["state"] for u in utts] == ["annotated", "clock_mismatch", "malformed", "no_row"]
    assert counts["rows_never_read_signer"] == 1
    assert utts[0]["truth"][0][1] == pytest.approx(10 / fps * (150 * 1.02 + 0.) / 150, rel=2e-2)       # mapped proportionally
    dup = {"asllrp-continuous": (asl[:1], fps), "rit-sentences": ([row("HOME", 1, 2, 1, 9, "1.mp4", "RIT_P02-s01")], 60000 / 1001)}
    with pytest.raises(ValueError):
        T.truth_join(recs[:1], dup, lambda g: g, signer_of=signer_of)
    unmapped = T.truth_join(recs[:1], tables, lambda g: None, signer_of=signer_of)[0][0]
    assert unmapped["state"] == "annotated" and unmapped["truth"] == [] and unmapped["unmapped"] == 1


def test_score_emissions_with_repeats():
    truth = [("HOME", 1., 1.5), ("HOME", 3., 3.5), ("CAR", 5., 5.4)]
    s = T.score_emissions([("HOME", 1.0, 1.5), ("HOME", 3.05, 3.5), ("HOME", 1.0, 1.5)], truth, ["HOME", "CAR"])
    assert s == dict(emitted=3, correct=2, centre_hits=3, present=3, absent=0)  # one truth occurrence matches one emission only
    t = T.summarise([s, T.score_emissions([("CAR", 9., 9.5)], truth, ["CAR"])])
    assert t["precision"] == .5 and t["recall"] == pytest.approx(2 / 4) and t["emitted"] == 4
    with pytest.raises(ValueError):
        T.score_emissions([("DOG", 0., 1.)], truth, ["HOME"])


# ---- plan, labels, gate, run ------------------------------------------------------------------------------------------------------

def test_candidates_use_exact_labels_only_and_count_numbered_variants():
    import dm_tier_a as TA
    labels = ["COURT", "ARREST1", "ARREST2", "BAT1", "BAT2", "I", "VOTE"]
    assert TA.lemma_candidates(["court", "arrest", "bat", "i", "vote"], set(labels)) == [("court", "COURT"), ("vote", "VOTE")]
    assert TA.numbered_variants(["court", "arrest", "bat", "zebra"], labels) == {"arrest": ["ARREST1", "ARREST2"], "bat": ["BAT1", "BAT2"]}


def test_plan_reads_bank_train_only():
    import dm_tier_a as TA
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    lem = dict(clips={f"0000001-{train[0]}": dict(episode=train[0], split="bank-train", lemmas=["court", "zzqx"]),
                      f"0000002-{train[1]}": dict(episode=train[1], split="bank-train", lemmas=["vote"]),
                      f"0000003-{dev[0]}": dict(episode=dev[0], split="bank-dev", lemmas=["court"])},
               bankable={"bank-train": {"court": 5, "arrest": 5}})
    s1 = dict(items={train[0]: [dict(item=f"{train[0]}@0-1000", clip=f"0000001-{train[0]}.mp4")],
                     train[1]: [dict(item=f"{train[1]}@0-1000", clip=f"0000002-{train[1]}.mp4")]})
    plan = TA.make_plan(lem, s1, ["COURT", "VOTE", "ARREST1", "ARREST2"], weeks=weeks)
    assert [r["clip"] for r in plan["items"]] == [f"0000001-{train[0]}", f"0000002-{train[1]}"]
    assert plan["items"][0]["control"] == [("vote", "VOTE")] and plan["counts"]["numbered_variants_excluded"] == 1
    bad = dict(lem, clips={f"0000009-{dev[0]}": dict(episode=dev[0], split="bank-train", lemmas=["court"])})
    with pytest.raises(PermissionError):
        TA.make_plan(bad, dict(items={dev[0]: [dict(item=f"{dev[0]}@0-1000", clip=f"0000009-{dev[0]}.mp4")]}), ["COURT"], weeks=weeks)


def test_chosen_gate_refusals():
    import dm_tier_a as TA
    ok = dict(kind="dm-news-bank-tier-a-validation", chosen=dict(gate=dict(min_score=-1, min_margin=-.5, min_loc_margin=1, length_penalty=0)),
              verdict=dict(void=False))
    assert TA.chosen_gate(ok).min_score == -1
    for bad in (dict(ok, chosen=None), dict(ok, verdict=dict(void=True)), dict(ok, verdict=None), dict(ok, kind="x")):
        with pytest.raises(SystemExit):
            TA.chosen_gate(bad)


def test_session_split_is_grouped():
    import dm_tier_a as TA
    halves = {TA.session_half(f"s{k}") for k in range(40)}
    assert halves == {"dev", "report"} and TA.session_half("s1") == TA.session_half("s1")


def test_spot_item_records_and_validation_scoring():
    import dm_tier_a as TA
    spans, score = peaks_case(frames=60, peaks=((10, 21),))

    class St:
        timestamps = np.zeros(60)
    label_index = {"VOTE": 1, "LAW": 0, "Y": 2}
    read = lambda state, sp, ids: compact_for(sp if len(sp) == len(spans) else T.window_spans(60), {1: score})   # noqa: E731
    item = dict(clip="0000001-2021.1.4", item="2021.1.4@0-1000", episode="2021.1.4", candidates=[("vote", "VOTE")], control=[("law", "LAW")])
    recs, info = TA.spot_item(item, St(), read, wb.Gate(-1., -1., 1.), label_index, {})
    assert len(recs) == 1 and recs[0]["word"] == "vote" and recs[0]["selector"] == wb.SELECTOR_RUN and info["control_emitted"] == 0
    u = dict(candidates=[("vote", "VOTE")], control=[("law", "LAW")], compact=compact_for(spans, {1: score}), spans=spans,
             truth=[("VOTE", 10 / 24, 22 / 24)])
    r = TA.read_clip(u, "candidates", wb.Gate(-1., -1., 1.), label_index, dict(labels={"VOTE": dict(core=dict(median=.5))}))
    assert r["emitted"] == 1 and r["correct"] == 1


# ---- the join into the bank's assignment -----------------------------------------------------------------------------------------

def test_tier_a_repeats_join_the_assignment():
    import dm_bank_spot as SP
    ep = TRAIN_EPS[0]
    lines = [dict(clip=f"0000001-{ep}", item=f"{ep}@0-1000", word="court", lo=10, hi=15, value=2., occurrence=0),
             dict(clip=f"0000001-{ep}", item=f"{ep}@0-1000", word="court", lo=40, hi=45, value=1.5, occurrence=1),
             dict(clip=f"0000001-{ep}", item=f"{ep}@0-1000", word="court", lo=20, hi=25, value=1., occurrence=2)]
    body = "".join(json.dumps(x) + "\n" for x in lines).encode()
    tier_a = SP.read_tier_a(body=body)
    res = [dict(lemma="vote", status="spotted", null=False, threshold=1., matches=[
        dict(clip=f"0000001-{ep}", item=f"{ep}@0-1000", episode=ep, distance=.5, lo=18, hi=30, positive=True, accepted=True)])]
    out, _ = SP.assign_clips(res, tier_a, items_a={f"0000001-{ep}": f"{ep}@0-1000"})
    got = sorted((o["lemma"], o["tier"], o["lo"], o["occurrence"]) for o in out)
    assert got == [("court", "A", 10, 0), ("court", "A", 40, 1), ("vote", "B", 18, 0)]   # the repeat at 20-25 overlaps vote
    assert all(o["item"] == f"{ep}@0-1000" for o in out)
    with pytest.raises(AssertionError):
        B.check_disjoint([B.Span("a", "A", 0, 5, 1.), B.Span("a", "A", 7, 9, 1.)])        # same word, same occurrence
    B.check_disjoint([B.Span("a", "A", 0, 5, 1.), B.Span("a", "A", 7, 9, 1., occurrence=1)])
    only_b = B.add_repeats([B.Span("a", "B", 0, 5, 1.)], [B.Span("a", "A", 7, 9, 1., occurrence=1)])
    assert len(only_b) == 1                                                  # a repeat joins only a word Tier A placed


# ---- no instrument -----------------------------------------------------------------------------------------------------------------

FORBIDDEN = ("state_to_text", "back_translator", "recognizer_corpora", "text_motion_retrieval", "rerank", "bt_corpora",
             "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation", "score_generated_retrieval",
             "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer", "transformers", "fingerspelling_grader",
             "train_text_to_motion")


def test_tier_a_import_closure_has_no_instrument():
    from tests.test_dm_bank import every_import
    for path in ("signtranslator/generation/dm_tier_a.py", "scripts/dm_tier_a.py"):
        mods = sorted(m for m in every_import(path) if m and m != "__future__")
        code = ("import sys, json, importlib; sys.path[:0] = ['scripts', '.']\n"
                f"for m in {mods!r}:\n    try:\n        importlib.import_module(m)\n    except ImportError:\n        pass\n"
                "import dm_tier_a, word_bank\nprint(json.dumps(sorted(sys.modules)))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        loaded = json.loads(out)
        assert sorted(n for n in loaded if any(f in n for f in FORBIDDEN)) == []
    names = set()
    for node in ast.walk(ast.parse((ROOT / "scripts/dm_tier_a.py").read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in wb.INSTRUMENT_RUNS:
            names.add(node.value)
    assert names == set()
    with pytest.raises(wb.InstrumentRefused):
        wb.check_selector_run("sign-recognizer-v2")


def test_launcher_standards():
    text = (ROOT / "runpod/fleet/dm_tier_a_launch.sh").read_text()
    assert "^[0-9a-f]{40}$" in text and "WORKERS" in text and "--smoke" in text and "ok=1" in text and "exit 1" in text
    assert "nproc" not in text.split("W=")[1].split("\n")[0]
    assert D.FILTERED_PREFIX not in text


def test_background_margins_equal_the_definition():
    rng = np.random.default_rng(3)
    spans = T.window_spans(40)
    score = rng.normal(size=len(spans))
    dis = wb.disjoint_matrix(spans)
    want = np.array([score[i] - np.median(score[dis[i]]) if dis[i].any() else -np.inf for i in range(len(score))])
    assert np.allclose(T.background_margins(spans, score), want)
    cache = {}
    compact = compact_for(spans, {1: score})
    a = T.label_reads(compact, spans, "VOTE", {"VOTE": 1}, cache)
    assert T.label_reads(compact, spans, "VOTE", {"VOTE": 1}, cache) is a and np.allclose(a[2], want)


def test_gate_grid_extends_the_location_floor_and_reports_edges():
    assert max(v for v in T.GATE_GRID["min_loc_margin"] if v is not None) > 1
    assert len(T.gate_grid()) == 8 * 7 * 8 * 2
    assert T.grid_edges(dict(min_score=-1., min_margin=-.5, min_loc_margin=8., length_penalty=0.)) == ["min_loc_margin=max", "length_penalty=min"]
    assert T.grid_edges(dict(min_score=-1., min_margin=-.5, min_loc_margin=2., length_penalty=1.)) == ["length_penalty=max"]


def test_validation_needs_the_declared_amendment(tmp_path):
    import hashlib
    import dm_tier_a as TA
    if TA.AMENDMENT_SHA256 != "PENDING":                                     # after the declaring commit the pin must hold
        assert TA.amendment_pinned() == hashlib.sha256(TA.AMENDMENT_FILE.read_bytes()).hexdigest()
    text = TA.AMENDMENT_FILE.read_bytes()[:4000].decode()
    assert "corrected re-measurement" in text and "draft" not in text.lower() and "55c5d772" in text
    p = tmp_path / "a.md"
    p.write_text("# amendment\n\nDeclared 2026-12-31 14:00 UTC\n")
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    assert TA.amendment_pinned(p, pin) == pin
    for bad in ("PENDING", "0" * 64):
        with pytest.raises(SystemExit):
            TA.amendment_pinned(p, bad)
    p.write_text("# amendment\n\nDeclared: PENDING\n")
    with pytest.raises(SystemExit, match="not declared"):
        TA.amendment_pinned(p, hashlib.sha256(p.read_bytes()).hexdigest())
    assert "--smoke 64" in (ROOT / "runpod/fleet/dm_tier_a_launch.sh").read_text().split("validate)")[1].split(";;")[0]
