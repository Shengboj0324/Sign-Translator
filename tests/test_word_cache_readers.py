"""``sample_entry`` (the one-reader wrapper) and ``sample_entry_readers``: the wrapper's five outputs are the one-reader read in
order, and the prior's PMI is computed once per sample exactly when some reader has no label (integration review, H2/H3/H8)."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import round20_word_cache as wc  # noqa: E402

SEEDS = [11, 12, 13, 14]


@pytest.fixture()
def fakes(monkeypatch):
    """Generation, resampling, the rate change, the recogniser and the PMI replaced by small deterministic stand-ins."""
    import signtranslator.generation.motion_rvq as mr
    import signtranslator.generation.rerank as rr
    import signtranslator.pose.resample as rs
    import evaluate_text_to_motion as etm
    import validate_sign_recognizer as vsr
    calls = {"pmi": 0}
    monkeypatch.setattr(mr, "generate_rvq_motion", lambda prior, tok, words, **k: ([float(k["seed"])], [f"codes{k['seed']}"]))
    monkeypatch.setattr(rs, "resample_motion", lambda raw, fps: raw)
    monkeypatch.setattr(etm, "at_rate", lambda state, fps: state)

    def logits_of(model, batch, device):                       # three classes; the label's logit falls with the seed
        s = batch[0]
        return torch.tensor([[model * 0.5, -0.07 * s, 0.03 * s]], dtype=torch.float32)
    monkeypatch.setattr(vsr, "logits_of", logits_of)

    def word_pmi(prior, entry, codes, seconds):
        calls["pmi"] += 1
        return {"pmi_per_code": -0.001 * int(codes[5:])}
    monkeypatch.setattr(rr, "word_pmi", word_pmi)
    return calls


def run_readers(readers):
    return wc.sample_entry_readers(SimpleNamespace(prior="p", tokenizer="t"), lambda x: x, readers, "go", 0.6, SEEDS,
                                   guidance=1.5, temperature=None, device="cpu")


def test_the_wrapper_returns_the_one_reader_read_in_order(fakes):
    index = {"go": 1}
    states, (read,), pmis = run_readers([(1.0, index, "go")])
    out = wc.sample_entry(SimpleNamespace(prior="p", tokenizer="t"), lambda x: x, 1.0, index, "go", "go", 0.6, SEEDS,
                          guidance=1.5, temperature=None, device="cpu")
    assert out == (states, read["probs"], read["logps"], read["ranks"], pmis)
    assert all(l < 0 for l in out[2]) and all(0 < p < 1 for p in out[1])      # log-probabilities, then probabilities
    assert out[1] != out[2] and out[2] == sorted(out[2], reverse=True)          # not swapped; falls with the seed
    assert out[4] == [] and fakes["pmi"] == 0                                   # labelled: no PMI


def test_the_pmi_is_computed_once_per_sample_only_when_a_reader_lacks_a_label(fakes):
    run_readers([(1.0, {"go": 1}, None)])
    assert fakes["pmi"] == len(SEEDS)
    fakes["pmi"] = 0
    _, reads, pmis = run_readers([(1.0, {"go": 1}, "go"), (2.0, {"go": 1}, None)])
    assert fakes["pmi"] == len(SEEDS) and len(pmis) == len(SEEDS)              # once per sample, not once per reader
    assert reads[1] == dict(probs=[], logps=[], ranks=[]) and len(reads[0]["logps"]) == len(SEEDS)
    fakes["pmi"] = 0
    run_readers([(1.0, {"go": 1}, "go"), (2.0, {"go": 1}, "go")])
    assert fakes["pmi"] == 0
