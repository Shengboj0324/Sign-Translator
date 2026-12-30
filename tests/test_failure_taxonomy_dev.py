"""The per-sentence failure taxonomy (scripts/failure_taxonomy_dev.py): the store guard, each missed event's cause and its order, the
sentence classes, timing flags, the episode-cluster bootstrap and the rows guard. Report only. No R2, no GPU, no instrument."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import failure_taxonomy_dev as T  # noqa: E402

D = len(T.DRAWS)


def unit(token="go", cls="verb", signed=True, substituted=False, hits=0, gloss_hits=0, keys=None, entry="go"):
    return dict(i=0, token=token, lemma=token, cls=cls, signed=signed, status="signed_exact" if signed else "dropped_unmatched",
                entry=entry if signed else None, substituted=substituted, homograph=False, keys=keys or [token],
                hits=[d < hits for d in range(D)], gloss_hits=[d < gloss_hits for d in range(D)])


def row(units, *, frames=96, vt_frames=96, seconds=4.0, words=None, spot=.5, spot_mm=.1, by_type=None, hyps=None):
    return dict(id="x", text="", episode="e", seconds=seconds, units=units, words=words if words is not None else ["go"] * max(len(units), 1),
                frames=frames, vt_frames=vt_frames, meaning=dict(by_type=by_type or {}), hypotheses=hyps or ["a."] * D,
                own=[0.] * D, blank_own=[0.] * D, deranged=[0.] * D, spot=[spot] * D, spot_mismatched=[spot_mm] * D)


VOCAB = frozenset({"go", "say", "new", "biden"})


# ---- store guard ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    f"{T.R20}/wrist-freeze-read/stage-b/draws/draw201/run-draw201.json",
    f"{T.R20}/dm70-fresh-v1/inputs/dm70-fresh-v1-test.json",
    f"{T.R20}/dm70-fresh-v1/inputs/fleurs-devtest-fresh-v1.json",
    f"{T.R20}/dm70-fresh-v1/protected/c20.json",
    f"{T.R20}/dm70-fresh-v1/protected/rater-draw.json",
    "derived/full-v1/how2sign/states/c00/clip.npz",
    "acquisition/x/how2sign/test/clip.npz",
    f"{T.R20}/reserve/set.json",
])
def test_guard_refuses_test_side_keys(key):
    with pytest.raises(SystemExit):
        T.GuardedStore.check(key)


def test_guard_allows_dev_set_and_stage_a():
    T.GuardedStore.check(T.DEV_SET[0])
    T.GuardedStore.check(f"{T.STAGE_A}/draws/draw221/run-draw221.json")
    T.GuardedStore.check(T.DM70_TRAIN_TSV)
    T.GuardedStore.check(T.POPSIGN_V1)


def test_guard_is_read_only():
    g = T.GuardedStore(object())
    with pytest.raises(SystemExit):
        g.put(f"{T.STAGE_A}/x.json", b"{}")


# ---- causes ----------------------------------------------------------------------------------------------------------------------------

def cause(u, **kw):
    kw = dict(dict(reader_gap=False, timing=False, spot_gap=.3), **kw)
    return T.unit_cause(u, 0, **kw)


def test_recovered_has_no_cause():
    assert cause(unit(hits=D)) is None


def test_cause_order():
    assert cause(unit(token="biden", cls="name", signed=False)) == "f"            # names before vocabulary
    assert cause(unit(token="7", cls="number", signed=True), reader_gap=True) == "f"
    assert cause(unit(signed=False), reader_gap=True) == "a"                      # vocabulary before reader gap
    assert cause(unit(substituted=True), reader_gap=True) == "g1"                 # reader gap before substitution
    assert cause(unit(substituted=True, gloss_hits=D)) == "g2"
    assert cause(unit(substituted=True), timing=True) == "b"                     # substitution before timing
    assert cause(unit(), timing=True) == "d"
    assert cause(unit(), spot_gap=.3) == "c2"
    assert cause(unit(), spot_gap=0.) == "c1"
    assert cause(unit(), spot_gap=None) == "c1"


# ---- timing ------------------------------------------------------------------------------------------------------------------------

def test_tempo_and_squeeze():
    # 2 signs in 48 frames = 24 frames per sign; real 4 s = 96 frames over 2 content words = 48 per word: tempo 0.5 (not below)
    r = row([unit(), unit()], frames=48, vt_frames=48, seconds=4.0, words=["go", "go"])
    t = T.timing_flags(r)
    assert t["tempo"] == pytest.approx(.5) and not t["flagged"]
    r = row([unit(), unit()], frames=46, vt_frames=46, seconds=4.0, words=["go", "go"])
    assert T.timing_flags(r)["flagged"]
    r = row([unit()], frames=96, vt_frames=200, seconds=4.0, words=["go"])
    assert T.timing_flags(r)["flagged"]                                            # squeezed below 0.75
    r = row([], frames=96, vt_frames=96, seconds=4.0, words=[])
    assert T.timing_flags(r)["tempo"] is None and not T.timing_flags(r)["flagged"]


# ---- sentence classes ------------------------------------------------------------------------------------------------------------

def test_main_reason_is_largest_cause():
    r = row([unit(signed=False, token="cat"), unit(signed=False, token="dog"), unit(token="go")])
    x = T.classify(r, VOCAB)
    assert x["events"]["a"] == 2 * D and x["events"]["c"] == D and x["cls"] == "a"
    assert x["present"] == ["a", "c"]


def test_tie_goes_to_f_first():
    r = row([unit(token="biden", cls="name", signed=False), unit(signed=False, token="cat")])
    assert T.classify(r, VOCAB)["cls"] == "f"


def test_carried_and_no_content():
    r = row([unit(hits=D), unit(token="say", hits=4)])
    assert T.classify(r, VOCAB)["cls"] == "carried"
    assert T.classify(row([], words=[]), VOCAB)["cls"] == "no_content"


def test_negation_lost_blocks_carried_and_counts_in_f():
    r = row([unit(hits=D)], by_type={"negation": {"critical": 1}}, hyps=["yes."] * D)
    x = T.classify(r, VOCAB)
    assert x["sub"]["f_negation"] == D and x["cls"] == "f"
    r = row([unit(hits=D)], by_type={"negation": {"critical": 1}}, hyps=["I don't."] * D)
    assert T.classify(r, VOCAB)["cls"] == "carried"


def test_grammar_class_when_words_arrive_but_sentence_does_not():
    # 3 signed of 3 (coverage 1), signed recall 0.5 (>= E_SIGNED_RECALL), content recall 0.5 is carried: make one unit unsigned
    us = [unit(hits=D), unit(token="say", hits=D // 2), unit(token="new", hits=D // 2), unit(token="cat", signed=False)]
    # coverage 0.75 >= 0.7, signed recall (8 + 4 + 4) / 24 = 0.667, content recall 16 / 32 = 0.5 -> carried
    assert T.classify(row(us), VOCAB)["cls"] == "carried"
    us[0] = unit(hits=D // 2)
    # signed recall 12 / 24 = 0.5, content recall 12 / 32 = 0.375 -> (e)
    x = T.classify(row(us), VOCAB)
    assert x["cls"] == "e" and "e" in x["present"]


def test_reader_gap_uses_vocabulary():
    r = row([unit(token="election", keys=["election"])])
    assert T.classify(r, VOCAB)["sub"] == {"g1": D}
    assert T.classify(r, VOCAB | {"election"})["sub"] == {"c2": D}


def test_draw_subset():
    r = row([unit(hits=4)])                 # recovered in draws 0-3 only
    assert T.classify(r, VOCAB, (0, 1, 2, 3))["cls"] == "carried"
    assert T.classify(r, VOCAB, (4, 5, 6, 7))["cls"] == "c"


# ---- bootstrap ---------------------------------------------------------------------------------------------------------------------

def test_cluster_share_and_ratio():
    flags = np.array([1, 0, 1, 1, 0, 0], bool)
    eps = ["a", "a", "b", "b", "c", "c"]
    s = T.cluster_share(flags, eps, boot=2000)
    assert s["share"] == pytest.approx(.5) and s["n"] == 3 and s["ci95"][0] <= .5 <= s["ci95"][1]
    r = T.cluster_ratio(np.array([1., 0, 2, 2, 0, 0]), np.array([2., 2, 2, 2, 2, 0]), eps, boot=2000)
    assert r["value"] == pytest.approx(5 / 10)
    one = T.cluster_ratio(np.array([1., 0, 0, 0, 0, 0]), np.array([1., 0, 0, 0, 0, 0]), eps, boot=500)
    assert np.isfinite(one["ci95"]).all()            # resamples without the sentence are dropped, not NaN


def test_rows_file_must_be_outside_repository(tmp_path):
    args = type("A", (), dict(cache_dir=str(tmp_path), output_file=str(tmp_path / "o.json"), report_file=str(tmp_path / "r.md"),
                              rows_file=str(ROOT / "reports" / "rows.json"), store="r2"))
    with pytest.raises((SystemExit, FileNotFoundError)):
        T.run_report(args)
