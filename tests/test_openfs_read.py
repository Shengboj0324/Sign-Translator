"""OpenFS reader wrapper: scoring helpers and the refusal without an isolated venv (no OpenFS code or weights needed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import openfs_read as ofs  # noqa: E402


def test_levenshtein_and_cer():
    assert ofs.levenshtein('kitten', 'sitting') == 3
    assert ofs.levenshtein('', 'abc') == 3
    assert ofs.cer('bob', 'bob') == 0.0
    assert ofs.cer('jad', 'jazz') == 0.5
    assert ofs.cer('x', '') is None


def test_score_letters_and_vocab():
    chars = ofs.CHECKPOINTS['recognizer'][2]
    row = ofs.score('kevin urley', 'Kevin Hurley 12', chars)
    assert row['ref_in_vocab'] == 'kevin hurley '
    assert row['ref_letters'] == 'kevinhurley'
    assert row['cer_letters'] == pytest.approx(1 / 11)
    assert not row['exact_letters']
    assert ofs.score('B O-B', 'bob', chars)['exact_letters']


def test_refuses_without_isolated_venv(tmp_path, monkeypatch):
    monkeypatch.delenv('OPENFS_VENV', raising=False)
    with pytest.raises(SystemExit, match='no OpenFS venv'):
        ofs.main(['--venv', str(tmp_path), 'read', '--keypoints-dir', str(tmp_path), '--checkpoint', 'recognizer',
                  '--output-file', str(tmp_path / 'r.jsonl')])


def test_checkpoint_table_is_eval_only():
    assert set(ofs.CHECKPOINTS) == {'recognizer', 'recognizer_plus', 'recognizer_fsboard'}
    assert 'EVAL-ONLY' in ofs.INSTRUMENT
