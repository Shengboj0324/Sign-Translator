"""Clean retrain stage 2: the CPU refits (scripts/clean_s2_refits.py) and PT3/PT5's decision code, with adversarial
cases: the clean stage-2 fit never reads the ASL Citizen map or ASL-LEX, a model carrying either is flagged, the
vocabulary bar's boundaries, the wrist bar's boundary, and PT5's draw order."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from tests.test_clean_tok_s1 import load  # noqa: E402

R = load("clean_s2_refits")
P3 = load("clean_s2_pt3")
P5 = load("clean_s2_pt5")


class Dict:
    def __init__(self, data):
        self.data, self.read = dict(data), []

    def get(self, key):
        self.read.append(key)
        return self.data[key]

    def exists(self, key):
        return key in self.data


def test_overlay_reads_local_first(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"local")
    s = R.OverlayStore(Dict({"a": b"remote", "b": b"remote-b"}), {"a": str(p)})
    assert s.get("a") == b"local" and s.get("b") == b"remote-b" and s.read == ["a", "b"]
    assert s.exists("a") and not s.exists("zz")


def test_clean_inputs_never_read_the_citizen_map_or_asllex():
    import round15_stage2_fit as fit
    mix = json.dumps(dict(records=[])).encode()
    data = {fit.KEYS["utterances"]: json.dumps(dict(items=[])).encode(), fit.KEYS["pairs"]: json.dumps(dict(pairs=[])).encode(),
            fit.KEYS["signbank_lexicon"]: b"{}", "mix": mix}
    store = Dict(data)                          # the banned keys are absent: reading one would raise KeyError
    parsed, shas = R.load_clean_inputs(store, "mix", hashlib.sha256(mix).hexdigest())
    assert parsed["citizen_map"] == {"mapping": {}} and parsed["asllex"] == []
    assert not {fit.KEYS[k] for k in R.NON_CLEAN_STAGE2_INPUTS} & set(store.read)
    with pytest.raises(SystemExit, match="does not match"):
        R.load_clean_inputs(store, "mix", "0" * 64)


def test_check_clean_model_flags_each_non_clean_trace():
    import round15_stage2_fit as fit
    good = dict(inputs={"k": "s"}, lexicon={"feet": dict(entry="foot", tier="signbank_variant")}, corpora=list(R.CLEAN_CORPORA))
    assert R.check_clean_model(good) == []
    assert R.check_clean_model(dict(good, inputs={fit.KEYS["asllex"]: "s"})) == ["a non-clean input is recorded"]
    assert R.check_clean_model(dict(good, inputs={fit.KEYS["citizen_map"]: "s"})) == ["a non-clean input is recorded"]
    assert R.check_clean_model(dict(good, lexicon={"x": dict(entry="y", tier="asllex_translation")})) == ["an ASL-LEX lexicon tier"]
    assert R.check_clean_model(dict(good, corpora=["asllvd-text-v1", "rit-text-r6", "wlasl-text-r6"])) == [
        "corpora are not ASLLVD and RIT"]


def test_clean_vocabulary_refuses_a_mix_with_research_corpora():
    rec = lambda c, t: dict(corpus=c, partition="train", text=t, usable={"continuous": ["body"]},       # noqa: E731
                            continuous=dict(seconds=1., state_key="k", status="converted", available_channels=["body"]))
    with pytest.raises(SystemExit, match="non-clean corpora"):
        R.clean_vocabulary(dict(records=[rec("asllvd-text-v1", "cat"), rec("wlasl-text-r6", "dog")]))


@pytest.mark.parametrize("n,passes", [(2079, True), (2100, True), (2121, True), (2078, False), (2122, False)])
def test_vocab_bar_boundaries(n, passes):
    rc = {f"w{i}": 1. for i in range(n)}
    assert R.vocab_report(rc, {"w0": 1.})["bar"]["passes"] is passes


def test_empty_density_is_the_median_of_nonempty_sentences(monkeypatch):
    import modality_read as M
    words = {"a b c": ["a", "b"], "d e": [], "f g h i": ["f"]}
    monkeypatch.setattr(M, "selection", lambda t, v, o: (None, words[t], [None] * len(words[t])))
    out = R.empty_density(list(words), {})
    from signtranslator.generation import timed_vocabulary as TVL
    from signtranslator.generation.composition_v2 import predicted_seconds
    f = {t: TVL.official_frames(predicted_seconds(R.DURATION, t)) for t in words}
    import numpy as np
    assert out["official_empty"] == 1 and out["official_nonempty"] == 2
    assert out["empty_density"] == round(float(np.median([2 * 24 / f["a b c"], 1 * 24 / f["f g h i"]])), 4)


@pytest.mark.parametrize("tc,d2,passes", [(1.05, 1., True), (1.0501, 1., False), (.5, 1., True), (float("nan"), 1., False)])
def test_pt3_bar_boundary(tc, d2, passes):
    assert P3.decide(tc, d2)["passes"] is passes


def test_pt3_measure_sample_is_c02_train_outside_the_fit_sample():
    recs = [dict(sign=f"s{i}", corpus=P3.H2S, partition="train", signer_component="c02" if i % 3 else "c04") for i in range(40)]
    recs += [dict(sign="v", corpus=P3.H2S, partition="val", signer_component="c02")]
    fit = {r["sign"] for r in P3.fit_sample(dict(records=recs), 5)}
    got = P3.measure_sample(dict(records=recs), fit, 10)
    assert len(got) == 10 and not {r["sign"] for r in got} & fit
    assert all(r["signer_component"] == "c02" and r["partition"] == "train" for r in got)
    assert [r["sign"] for r in got] == sorted((r["sign"] for r in got), key=lambda s: hashlib.sha256(f"clean-s2-pt3|{s}".encode()).hexdigest())


def test_pt5_order_is_draw_sets_and_caps_per_video():
    import timed_vocab_read as TV
    rows = [dict(vid=f"c{i}", yid=f"v{i % 7}") for i in range(60)]
    full = P5.ordered_capped(rows)
    assert len(full) == 14 and max(__import__("collections").Counter(r["yid"] for r in full).values()) == 2
    assert full[:10] == TV.draw_set(rows, n=10, per_video=2, salt=P5.S_SALT)
    with pytest.raises(SystemExit):
        TV.draw_set(rows, n=15, per_video=2, salt=P5.S_SALT)


def test_clean_empty_density_applies_inside_only():
    from signtranslator.generation import timed_vocabulary as TVL
    before = TVL.timed_frames(24, 0, 0., 3, 1.)
    with R.clean_empty_density():
        inside = TVL.timed_frames(24, 0, 0., 3, 1.)
        assert TVL.EMPTY_DENSITY == 1.2824
    assert TVL.timed_frames(24, 0, 0., 3, 1.) == before
    assert before == max(24, __import__("math").ceil(24 * 3 / 1.2824 - 1e-9))
    assert inside == max(24, __import__("math").ceil(24 * 3 / 1.1818 - 1e-9)) and inside > before
    with pytest.raises(ZeroDivisionError):
        with R.clean_empty_density():
            1 / 0
    assert TVL.timed_frames.__kwdefaults__["empty_density"] == 1.2824
