"""PT10 (reports/clean_retrain_s2_pt10_bars.md): the control's reproduction rule and the bar's decision."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def load():
    spec = importlib.util.spec_from_file_location("clean_s2_pt10", ROOT / "scripts/clean_s2_pt10.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = load()


class _C:
    def __init__(self, v):
        self.values = np.asarray(v, float)


class _S:
    def __init__(self, scale=1., n=5):
        self.channels = {c: _C(np.arange(n * 3).reshape(n, 3) * scale + 1) for c in ("body", "left_hand", "right_hand")}


def test_relative_l2_and_control_rule():
    assert P.relative_l2(_S(), _S()) == 0.
    assert P.relative_l2(_S(1.0005), _S()) < 1e-3 < P.relative_l2(_S(1.01), _S())
    assert P.relative_l2(_S(n=4), _S()) == float("inf")                    # different lengths never reproduce
    assert P.control_passes([1e-4] * 4 + [1.]) and not P.control_passes([1e-4] * 3 + [1.] * 2)
    assert P.control_passes([1e-3] * 4 + [1.])                            # the tolerance is inclusive


@pytest.mark.parametrize("joints,outcome,draws", [
    ((.80, .9, .95), "PROCEED", 16), ((.79, .80, .95), "PROCEED", 24), ((.5, .7, .81), "PROCEED", 32),
    ((.5, .7, .79), "STOP", None)])
def test_decision(joints, outcome, draws):
    rows = [dict(draws=k, joint=j, usd_upper=70. + k) for k, j in zip((16, 24, 32), joints)]
    out = P.decide(rows)
    assert out["outcome"] == outcome and out["draws"] == draws


def test_decision_respects_the_cost_bound():
    rows = [dict(draws=16, joint=.5, usd_upper=70.), dict(draws=24, joint=.9, usd_upper=131.), dict(draws=32, joint=.9, usd_upper=140.)]
    assert P.decide(rows)["outcome"] == "STOP"
