"""FSboard validation/test draw for the avatar v2 adoption test: eligibility, ranking, roles; fetch approval."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fsboard_valtest_fetch as F  # noqa: E402


def _row(signer, k, *, fs=True, sensitive=False, phrase="abc def", span=(1.0, 4.0)):
    return dict(signingType="fs" if fs else "word", sensitiveContent=sensitive, phrase=phrase, signerId=signer,
                clipFilename=f"{signer}_{k}.mp4", clipFileSize=1000 + k, clipFileMd5=f"{k:032x}",
                annotationStartTimeS=span[0], annotationEndTimeS=span[1], clipStartTimeS=0., clipEndTimeS=10.)


def test_draw_is_deterministic_eligible_ranked_and_split_into_draw_and_pool():
    meta = {"validation": [_row("aaaa", k) for k in range(60)]
            + [_row("aaaa", 100, fs=False), _row("aaaa", 101, sensitive=True), _row("aaaa", 102, phrase="a-b"),
               _row("aaaa", 103, span=(0., 9.)), _row("aaaa", 104, span=(0., 1.))],
            "test": [_row("bbbb", k) for k in range(12)]}
    rows = F.draw_rows(meta)
    assert rows == F.draw_rows(meta)
    a = [r for r in rows if r["signer"] == "aaaa"]
    b = [r for r in rows if r["signer"] == "bbbb"]
    assert len(a) == F.N_DRAW + F.N_POOL and len(b) == 12
    assert all(int(r["name"].split("_")[1][:-4]) < 100 for r in a)          # ineligible clips never drawn
    keys = [hashlib.sha256((F.SALT + r["name"]).encode()).hexdigest() for r in a]
    assert keys == sorted(keys)
    assert [r["role"] for r in a] == ["draw"] * F.N_DRAW + ["pool"] * F.N_POOL
    assert all("phrase" not in r for r in rows)                             # only a hash of the text is listed


def test_fetch_refuses_without_a_matching_owner_approval(tmp_path):
    listing = tmp_path / "list.json"
    listing.write_text('{"rows": []}')
    approval = tmp_path / "approval.json"
    with pytest.raises(SystemExit):
        F.check_approval(approval, listing)                               # no record
    import json
    good = dict(owner_words="yes, fetch them", utc="2026-12-29T16:05Z", where="chat",
                list_sha256=hashlib.sha256(listing.read_bytes()).hexdigest())
    for bad in (dict(good, owner_words=""), dict(good, utc="tomorrow"), dict(good, list_sha256="0" * 64)):
        approval.write_text(json.dumps(bad))
        with pytest.raises(SystemExit):
            F.check_approval(approval, listing)
    approval.write_text(json.dumps(good))
    assert F.check_approval(approval, listing)["owner_words"] == "yes, fetch them"
    with pytest.raises(SystemExit):                                       # the committed record does not exist yet
        F.main(["fetch", "--work-dir", str(tmp_path)])
