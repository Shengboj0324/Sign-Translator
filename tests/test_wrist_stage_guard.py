"""The DRAFT wrist read's two-stage store guard (scripts/wrist_comp/stage_guard.py, review B1): stage A opens the dev set and never
the test set; stage B opens the test set only after stage A's verdict is stored and never the dev set; the draws are disjoint."""
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts"), str(Path(__file__).resolve().parents[1] / "scripts" / "wrist_comp")]
import dm70_fresh_set as F  # noqa: E402
import fresh_baseline_read as FB  # noqa: E402
import modality_read as M  # noqa: E402
import stage_guard as G  # noqa: E402

TEST, DEV, FLEURS = (F.FINAL_SETS[k][0] for k in ("dm70-fresh-v1-test", "dm70-fresh-v1-dev", "fleurs-devtest-fresh-v1"))
DEV_STATE = f"{FB.EXT}/states/dm70/devclip1.npz"
TEST_STATE = f"{FB.EXT}/states/dm70/testclip1.npz"


def test_stage_a_opens_dev_only():
    names = frozenset({("dm70", "devclip1")})
    assert G.allowed(DEV, "A") and G.allowed(DEV_STATE, "A", names=names)
    assert not G.allowed(TEST, "A") and not G.allowed(FLEURS, "A")
    assert not G.allowed(TEST_STATE, "A", names=names)
    assert not G.allowed(DEV_STATE, "A")                                  # no names: no state
    assert not G.allowed(M.C20[0], "A")
    assert G.allowed(f"{G.PREFIX}/stage-a/draws/x.json", "A")


def test_stage_b_waits_for_stage_a_and_never_opens_dev():
    names = frozenset({("dm70", "testclip1")})
    assert not G.allowed(TEST, "B") and not G.allowed(TEST_STATE, "B", names=names)
    assert G.allowed(TEST, "B", stage_a_done=True) == FB.allowed(TEST)
    assert G.allowed(TEST, "B", stage_a_done=True)
    assert not G.allowed(DEV, "B", stage_a_done=True)
    assert not G.allowed(M.C20[0], "B", stage_a_done=True)


def test_draws_are_disjoint():
    assert not set(G.STAGE_A_DRAWS) & set(G.STAGE_B_DRAWS)
    assert not set(G.STAGE_A_DRAWS) & {217, 218, 219, 220}                 # the development reads' draws
    G.check_draws("A", G.STAGE_A_DRAWS)
    G.check_draws("B", G.STAGE_B_DRAWS)
    with pytest.raises(SystemExit):
        G.check_draws("A", [201])
    with pytest.raises(SystemExit):
        G.check_draws("B", [221])
    with pytest.raises(ValueError):
        G.allowed(TEST, "C")
