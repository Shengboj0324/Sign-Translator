"""W2(b) finger filter in the composition path (scripts/round15_compose_eval.py): --finger-filter on every composed form,
--finger-filter-report's paired <variant>@fingers form, settings recorded only when on, refusals, and the pairing rule."""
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


def test_the_options_are_off_by_default():
    assert ce.ROUND20_DEFAULTS["finger_filter"] is None and ce.ROUND20_DEFAULTS["finger_filter_report"] is None
    from scripts.round20_compare import GENERATION_ROUND20, PAIRING_ROUND20
    assert "finger_filter" in PAIRING_ROUND20 and "finger_filter" in GENERATION_ROUND20


def test_the_report_forms_pair_filtered_with_unfiltered(tmp_path, stage2_store, likelihood_stub, predicted):  # noqa: F811
    store, sha, *_ = stage2_store
    ssha, texts = put_set(store, sha)
    base = ["--sentences-key", "sets/d20.json", "--sentences-sha256", ssha, "--variants", "core_crossfade", "--likelihood",
            "--predicted-duration"]
    assert ce.main(run_args(tmp_path, sha, *base, "--output-key", "e/plain.json")) == 0
    assert ce.main(run_args(tmp_path, sha, *base, "--finger-filter-report", "5,4", "--finger-filter-report", "1.9,1",
                            "--output-key", "e/f.json")) == 0
    plain, shard = (json.loads(store.get(k)) for k in ("e/plain.json", "e/f.json"))
    assert "finger_filter_report" not in plain["settings"]["round20"] and "finger_filter" not in plain["settings"]["round20"]
    st = shard["settings"]["round20"]
    assert st["finger_filter_report"] == [[5.0, 4], [1.9, 1]] and "finger_filter" not in st
    rest = dict(st); rest.pop("finger_filter_report")
    assert rest == plain["settings"]["round20"]                                 # nothing else moves
    pred = f"core_crossfade{ce.PREDICTED}"
    forms = [ce.fingers_form("core_crossfade", 5., 4), ce.fingers_form("core_crossfade", 1.9, 1)]
    assert forms == ["core_crossfade@fingers-5-4", "core_crossfade@fingers-1.9-1"]
    moved = 0
    for a, b in zip(plain["clips"], shard["clips"]):
        assert a["hypotheses"] == {k: v for k, v in b["hypotheses"].items() if k not in forms}   # every other form as before
        assert a["likelihood"] == {k: v for k, v in b["likelihood"].items() if k not in forms}
        assert a["spotting"] == {k: v for k, v in b["spotting"].items() if k not in forms}
        assert "fingers" not in a and set(b["fingers"]["core_crossfade"]["speed"]) == {pred, *forms}
        speeds = b["fingers"]["core_crossfade"]["speed"]
        for f in forms:
            assert set(b["spotting"][f]) == {"own", "mismatched"}
            moved += b["likelihood"][f][0] != b["likelihood"][pred][0]
            if speeds[pred] is not None:
                assert speeds[f] < speeds[pred]                                 # the filter calms the fingers
        if speeds[pred] is not None:
            assert speeds[forms[1]] < speeds[forms[0]]                          # 1.9 Hz calmer than 5 Hz
    assert moved > 0                                                            # the stub reads the right hand: filtered
    merge(tmp_path, "e/f.json", "e/fm.json")
    m = json.loads(store.get("e/fm.json"))
    for f in forms:
        row = m["likelihood"]["forms"][f]
        assert {"minus_unfiltered", "minus_blank_at_predicted_length", "minus_blank"} <= set(row)
        assert f in m["forms"] and f in m["motion"]
        # wrist motion does not change: the filter touches only the finger channels
        assert m["motion"][f]["wrist_speed"] == m["motion"][pred]["wrist_speed"]


def test_the_filter_on_every_composed_form_is_a_declared_difference(tmp_path, stage2_store, likelihood_stub, predicted):  # noqa: F811
    store, sha, *_ = stage2_store
    ssha, _ = put_set(store, sha)
    base = ["--sentences-key", "sets/d20.json", "--sentences-sha256", ssha, "--variants", "core_crossfade", "--likelihood",
            "--predicted-duration"]
    assert ce.main(run_args(tmp_path, sha, *base, "--output-key", "e/a.json")) == 0
    assert ce.main(run_args(tmp_path, sha, *base, "--finger-filter", "1.9", "--output-key", "e/b.json")) == 0
    a, b = (json.loads(store.get(k)) for k in ("e/a.json", "e/b.json"))
    assert b["settings"]["round20"]["finger_filter"] == [1.9, 1]
    for x, y in zip(a["clips"], b["clips"]):
        assert x["likelihood"]["real"] == y["likelihood"]["real"] and x["likelihood"]["blank"] == y["likelihood"]["blank"]
        assert x["plans"] == y["plans"] and x["frames_reference"] == y["frames_reference"]     # the clock and plan kept
    assert any(x["likelihood"]["core_crossfade"] != y["likelihood"]["core_crossfade"] for x, y in zip(a["clips"], b["clips"]))
    from scripts.round20_compare import check_pairable, setting_differences
    merge(tmp_path, "e/a.json", "e/am.json")
    merge(tmp_path, "e/b.json", "e/bm.json")
    ma, mb = (json.loads(store.get(k)) for k in ("e/am.json", "e/bm.json"))
    assert setting_differences(ma, mb) == ["finger_filter"]
    with pytest.raises(SystemExit, match="not paired"):
        check_pairable(ma, mb)
    check_pairable(ma, mb, declared=("finger_filter",))


@pytest.mark.parametrize("bad", [["--finger-filter", "0"], ["--finger-filter", "13"], ["--finger-filter", "2,9"],
                                 ["--finger-filter-report", "x"], ["--finger-filter-report", "1.9"],
                                 ["--finger-filter-report", "1.9", "--finger-filter-report", "1.9,1", "--predicted-duration"],
                                 ["--finger-filter-report", "1.9", "--finger-filter", "1.9", "--predicted-duration"]])
def test_refusals(tmp_path, stage2_store, bad):  # noqa: F811
    store, sha, *_ = stage2_store
    with pytest.raises(SystemExit):
        ce.main(run_args(tmp_path, sha, *bad, "--output-file", str(tmp_path / "y.json")))
