"""The wrist read's engine helpers (scripts/wrist_comp/engine.py): state reuse is keyed on the variant (review B2), variants are
checked, and the reader's texts must be the plan's (review N3)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "wrist_comp"))
import engine as E  # noqa: E402
from tests.test_transition_model import random_state  # noqa: E402


def _fake_compose(calls):
    def compose(words, groups, frames, variant, **kw):
        calls.append(variant)
        return random_state(frames, seed=len(calls)), dict(variant=variant)
    return compose


def test_cache_never_serves_the_base_state_to_a_variant():
    calls = []
    c = E.VariantCache(_fake_compose(calls))
    b = c.get(["a"], [None], 6, None)
    a1 = c.get(["a"], [None], 6, {"trim": .2})
    assert a1 is not b and len(calls) == 2 and c.copies == 0
    assert c.get(["a"], [None], 6, {}) is b and c.copies == 1            # the base under {} is the base
    assert c.get(["a"], [None], 6, {"trim": .2}) is a1 and c.copies == 2
    assert c.get(["a"], [None], 6, {"trim": .15}) is not a1
    assert len(set(c.digests.values())) == 3


def test_check_variant():
    assert E.check_variant(None) == {}
    assert E.check_variant({"trim": .2, "final": 1.67}) == {"trim": .2, "final": 1.67}
    with pytest.raises(ValueError):
        E.check_variant({"trim_trail": .2})
    with pytest.raises(ValueError):
        E.check_variant({"margin": 0})


def test_check_texts():
    E.check_texts(["a", "b"], ["a", "b"])
    with pytest.raises(SystemExit):
        E.check_texts(["a", "b"], ["a", "c"])
    with pytest.raises(SystemExit):
        E.check_texts(["a"], ["a", "b"])
