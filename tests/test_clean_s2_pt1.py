"""Clean retrain stage 2 PT1: the C nearest-neighbour kernel against its Python reference, exact tie credit, the
permutation control, the code statistics and the bar (reports/clean_retrain_s2_prep_bars.md PT1)."""
import importlib.util
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

spec = importlib.util.spec_from_file_location("clean_s2_pt1", ROOT / "scripts/clean_s2_pt1.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")


@pytest.fixture(scope="module")
def so(tmp_path_factory):
    return M.kernel(str(tmp_path_factory.mktemp("build")))


@pytest.mark.parametrize("a,b,d", [("", "", 0), ("abc", "", 3), ("", "ab", 2), ("kitten", "sitting", 3),
                                   ("flaw", "lawn", 2), ("aaaa", "aaaa", 0), ("abcd", "dcba", 4)])
def test_levenshtein_reference_known_values(a, b, d):
    assert M.levenshtein(a, b) == d == M.levenshtein(b, a)


def test_c_levenshtein_matches_reference_on_random_code_sequences(so):
    rng = np.random.default_rng(3)
    for _ in range(300):
        a = rng.integers(0, 6, size=rng.integers(1, 40)); b = rng.integers(0, 6, size=rng.integers(1, 40))
        assert M.lev_c(so, a, b) == M.levenshtein(a.tolist(), b.tolist())
    big = rng.integers(0, 512, size=480); assert M.lev_c(so, big, big[::-1]) == M.levenshtein(big.tolist(), big[::-1].tolist())


def random_clips(rng, n, P=4, alphabet=4, lo=2, hi=9):
    return [rng.integers(0, alphabet, size=(rng.integers(lo, hi), P)).astype(np.int32) for _ in range(n)]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_kernel_matches_reference_search_including_ties(so, seed):
    rng = np.random.default_rng(seed)
    seqs = random_clips(rng, 24, alphabet=2 + seed % 2)           # tiny alphabets: many exact ties
    entries = rng.integers(0, 6, size=len(seqs)).tolist()
    queries = list(range(len(seqs)))
    got = M.nearest(so, seqs, entries, queries, p_small=3)
    ref = M.nearest_reference(seqs, entries, queries, 3)
    for k, row in enumerate(ref):
        for s in (0, 1):
            num, den = got["best_num"][k, s], got["best_den"][k, s]
            assert num * row[s]["best"].denominator == den * row[s]["best"].numerator
            t = got["tie_count"][k, s]
            assert t == len(row[s]["ties"])
            assert sorted(got["ties"][k, s, :t].tolist()) == sorted(row[s]["ties"])
            assert got["tie_same"][k, s] == row[s]["same"]


def test_fractional_tie_credit_and_self_exclusion(so):
    # clip 0's two nearest candidates tie exactly; one shares its entry -> credit 1/2; a clip never matches itself
    seqs = [np.array([[1, 1, 1, 7]] * 3, np.int32), np.array([[1, 1, 2, 7]] * 3, np.int32),
            np.array([[1, 2, 1, 7]] * 3, np.int32), np.array([[9, 9, 9, 9]] * 3, np.int32)]
    entries = [0, 0, 1, 2]
    res = M.nearest(so, seqs, entries, [0], p_small=3)
    assert res["tie_count"][0, 0] == 2 and res["tie_same"][0, 0] == 1
    assert M.accuracy_from(res, 0) == pytest.approx(.5)
    same = [np.array([[5, 5, 5, 5]] * 2, np.int32)] * 3
    res = M.nearest(so, same, [0, 1, 1], [0, 1, 2], p_small=3)
    assert res["tie_count"][:, 0].tolist() == [2, 2, 2]       # identical clips tie; the query itself is never a candidate
    assert res["tie_same"][:, 0].tolist() == [0, 1, 1]


def test_distance_uses_the_longer_length_and_the_manual_parts_only(so):
    # the face part (index 3) differs wildly but the primary set reads parts 0-2 only
    q = np.array([[1, 1, 1, 0]] * 4, np.int32)
    near_manual = np.array([[1, 1, 1, 9]] * 4, np.int32)           # manual 0, face 4
    near_face = np.array([[1, 1, 2, 0]] * 4, np.int32)             # manual 4/12, face 0
    res = M.nearest(so, [q, near_manual, near_face], [0, 1, 2], [0], p_small=3)
    assert res["ties"][0, 0, 0] == 1 and res["best_num"][0, 0] == 0
    # all four parts: both candidates are 4 edits over 4 parts x 4 steps, an exact tie
    assert res["tie_count"][0, 1] == 2 and sorted(res["ties"][0, 1, :2].tolist()) == [1, 2]
    # longer length normalises: 1 edit against length 10 beats 1 edit against length 2
    a = np.zeros((10, 4), np.int32); b = a.copy(); b[0] = 1
    c = np.zeros((2, 4), np.int32); d = c.copy(); d[0] = 1
    res = M.nearest(so, [a, b, c, d], [0, 1, 2, 3], [0], p_small=3)
    assert res["ties"][0, 0, 0] == 1


def test_permutation_control_uses_stored_ties_and_drops_accuracy(so):
    rng = np.random.default_rng(7)
    base = [rng.integers(0, 50, size=(12, 4)).astype(np.int32) for _ in range(30)]
    seqs, entries = [], []
    for e, proto in enumerate(base):                                # 30 entries, 3 noisy copies each: learnable
        for _ in range(3):
            s = proto.copy(); s[rng.integers(0, 12, size=2)] = rng.integers(0, 50, size=(2, 4))
            seqs.append(s); entries.append(e)
    queries = list(range(len(seqs)))
    res = M.nearest(so, seqs, entries, queries, p_small=3)
    real = M.accuracy_from(res, 0)
    perm = M.permuted_accuracy(res, queries, entries, 0, seed=0)
    assert real > .95 and perm["accuracy"] < .2 and perm["not_scored"] == 0
    assert M.decide(real, real, real - perm["accuracy"])["passes"]
    with pytest.raises(ValueError, match="every clip searched"):
        M.permuted_accuracy(M.nearest(so, seqs, entries, queries[:10], p_small=3), queries[:10], entries, 0)


def test_decide_boundaries():
    assert M.decide(.50, .55, .2)["passes"]                          # exactly -0.05: passes
    assert not M.decide(.4999, .55, .2)["passes"]
    void = M.decide(.9, .5, .0999)
    assert not void["valid"] and not void["passes"]                   # the measure cannot tell entries apart: void = fail
    assert M.decide(.9, .5, .10)["valid"]


def test_code_statistics_uniform_and_deterministic():
    seqs = [np.array([[0], [1], [2], [3]] * 50, np.int64)]
    st = M.code_statistics(seqs, 8)[0]
    assert st["perplexity"] == pytest.approx(4., rel=1e-3)
    assert st["bigram_conditional_entropy"] == pytest.approx(0., abs=1e-9)
    rnd = [np.random.default_rng(0).integers(0, 8, size=(4000, 1))]
    st = M.code_statistics(rnd, 8)[0]
    assert st["bigram_conditional_entropy"] == pytest.approx(np.log(8), abs=.05)


def test_entry_of_normalises_like_the_vocabulary():
    assert M.entry_of("Hello, World") == M.entry_of("hello world")


def test_round2_validity_is_relative_to_chance_and_the_added_condition_tightens():
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_s2_pt1_r2", Path(__file__).resolve().parents[1] / "scripts/clean_s2_pt1.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ok = m.decide_round2(.0817, .0007, .0855, .0008, 10319)
    assert ok["valid"] and ok["c0"] and ok["passes"] and ok["ratio_to_chance"] > 100
    assert not m.decide_round2(.0817, .0007, .0079, .0008, 10319)["valid"]          # 9.9 x chance: void
    assert not m.decide_round2(.0817, .0007, .02, .01, 100)["valid"]                 # 2 x chance, few queries: void
    assert not m.decide_round2(.03, .0007, .0855, .0008, 10319)["passes"]           # C0 holds (>= .0355?) no: .03 < .0355
    half = m.decide_round2(.045, .0007, .0855, .0008, 10319)                         # C0 holds, but only 52% of d2 above chance
    assert half["c0"] and half["passes"]
    below = m.decide_round2(.04, .0007, .0855, .0008, 10319)                         # C0 holds (.04 >= .0355), 46% above chance
    assert below["c0"] and not below["passes"]
