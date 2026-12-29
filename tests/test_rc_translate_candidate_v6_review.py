"""Independent review of candidate v6 (reports/wrist_freeze_review.md): the variant-aware compose check must refuse a freeze whose
state and frozen-frame count disagree (a mutant that drops the check survived tests/test_rc_translate_candidate_v6.py)."""
import pytest

import tests.test_rc_translate_candidate_v6 as V6

# the synthetic world's fixtures and helpers (not its tests, which run in their own module)
globals().update({k: v for k, v in vars(V6).items() if not k.startswith(("test_", "__"))})
ROOT, SID, TEXT, run = V6.ROOT, V6.SID, V6.TEXT, V6.run


@pytest.mark.parametrize("held", [0, 3])
def test_the_compose_check_refuses_a_freeze_whose_count_and_state_disagree(t6, monkeypatch, held):  # noqa: F811
    """held 3: the freeze's state is R+P+L's although it counts 3 frozen frames; held 0: it changes the state although it counts none."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "wrist_comp"))
    import engine as ENG
    real = ENG.compose_variant

    def lying(b, res, states, words, groups, frames, variant, **kw):
        st, rec = real(b, res, states, words, groups, frames, None if (variant and held) else variant, **kw)
        if variant:
            if not held:
                from dataclasses import replace
                c = st.channels["body"]
                st = replace(st, channels=dict(st.channels, body=replace(c, values=c.values * 1.001)))
            rec = dict(rec, frozen_frames=held)
        return st, rec
    monkeypatch.setattr(ENG, "compose_variant", lying)
    with pytest.raises(SystemExit, match="disagree"):
        run(t6, TEXT, "lying", "--config", "rc0-candidate-v6", "--sample-id", SID)
