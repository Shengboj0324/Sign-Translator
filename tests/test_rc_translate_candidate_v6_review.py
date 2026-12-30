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


def test_the_pins_file_of_another_kind_is_refused(tmp_path, monkeypatch):
    """Re-review of N6: a pins file with only its kind changed, at its own pinned hash, switches v6 off."""
    import hashlib
    import json
    import scripts.rc_translate as rc
    body = json.loads(rc.WF_CODE_PINS.read_text())
    edited = tmp_path / "pins.json"
    edited.write_text(json.dumps(dict(body, kind="rc0-candidate-v5-code-pins")))
    monkeypatch.setattr(rc, "WF_CODE_PINS", edited)
    monkeypatch.setattr(rc, "WF_CODE_PINS_SHA256", hashlib.sha256(edited.read_bytes()).hexdigest())
    assert any("kind and files only" in m for m in rc.wfreeze_code_misses())
