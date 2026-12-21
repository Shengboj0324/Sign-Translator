"""The NMM layer in the composition path (scripts/round15_compose_eval.py --nmm): off by default with nothing recorded, and
when on only the face and head move, so every hand-reading score is unchanged and the one setting difference is ``nmm``."""
import json

import pytest

import scripts.round15_compose_eval as ce
from tests.test_round15_compose_eval import run_args
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401
from tests.test_round20_eval import likelihood_stub, merge, put_set  # noqa: F401  (fixture)


@pytest.fixture
def predicted(monkeypatch):
    from signtranslator.generation import composition_v2 as cv2
    monkeypatch.setattr(cv2, "fit_duration_model", lambda manifest: dict(intercept=.4, slope=.05, records=1))


def test_the_layer_moves_no_hand_score_and_is_the_only_setting_difference(tmp_path, stage2_store, likelihood_stub,  # noqa: F811
                                                                          predicted):
    store, sha, *_ = stage2_store
    ssha, texts = put_set(store, sha)
    base = ["--sentences-key", "sets/d20.json", "--sentences-sha256", ssha, "--variants", "core_crossfade", "--likelihood",
            "--predicted-duration"]
    assert ce.main(run_args(tmp_path, sha, *base, "--output-key", "e/a.json")) == 0
    assert ce.main(run_args(tmp_path, sha, *base, "--nmm", "--output-key", "e/b.json")) == 0
    a, b = (json.loads(store.get(k)) for k in ("e/a.json", "e/b.json"))
    assert "nmm" not in a["settings"]["round20"]
    assert b["settings"]["round20"]["nmm"]["version"] == "nmm-layer-v2"
    rest = dict(b["settings"]["round20"]); rest.pop("nmm")
    assert rest == a["settings"]["round20"]
    for x, y in zip(a["clips"], b["clips"]):
        assert x["likelihood"] == y["likelihood"] and x["hypotheses"] == y["hypotheses"]      # hands untouched
        assert x["plans"] == y["plans"] and x["frames_reference"] == y["frames_reference"]    # the clock and plan kept
    from scripts.round20_compare import check_pairable, setting_differences
    merge(tmp_path, "e/a.json", "e/am.json")
    merge(tmp_path, "e/b.json", "e/bm.json")
    ma, mb = (json.loads(store.get(k)) for k in ("e/am.json", "e/bm.json"))
    assert setting_differences(ma, mb) == ["nmm"]
    with pytest.raises(SystemExit, match="not paired"):
        check_pairable(ma, mb)


def test_refused_with_extra_vocabulary(tmp_path, stage2_store, capsys):  # noqa: F811
    store, sha, *_ = stage2_store
    with pytest.raises(SystemExit):
        ce.main(run_args(tmp_path, sha, "--nmm", "--vocabulary-extra-file", "x.json", "--vocabulary-extra-sha256", "0" * 64,
                         "--vocabulary-extra-top", "5", "--output-key", "e/x.json"))
    assert "--nmm reads the selection's own rows" in capsys.readouterr().err


def test_the_default_export_index_settings_are_unchanged():
    import argparse
    base = dict(output_key="o", store="s", command="run", export_prefix="p", export_arm="a", clips=5, seed=0)
    off = ce.export_settings(argparse.Namespace(**base, nmm=False))
    assert off == ce.export_settings(argparse.Namespace(**base)) and "nmm" not in off      # as before the option existed
    on = ce.export_settings(argparse.Namespace(**base, nmm=True, nmm_vocab={"x": 1.}))
    assert on["nmm"] is True and "nmm_vocab" not in on
