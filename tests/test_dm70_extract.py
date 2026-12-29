"""scripts/dm70_extract.py: no instrument in the import closure, the store guard, the hand-presence threshold, and the recorded
loop (replacements in hashed order, k raised only by recorded steps, refused.json, DONE.json last), with a fake extractor."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import dm70_extract as E  # noqa: E402
import dm70_fresh_set as F  # noqa: E402
from signtranslator.data.text_motion_dataset import DirectoryStore  # noqa: E402


def forbidden(names):
    return sorted(n for n in names if any(f in n for f in E.FORBIDDEN_MODULES))


def test_import_closure_has_no_instrument():
    pytest.importorskip("mediapipe")
    code = ("import sys, json; sys.path[:0] = ['scripts', '.']; import dm70_extract as E; E.load_extractor(); "
            "print(json.dumps(sorted(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    mods = json.loads(out)
    assert "signtranslator.data_engineering.video_landmarks" in mods and "acquire_youtube_asl" in mods
    assert forbidden(mods) == []


def test_static_imports_have_no_instrument():
    names = set()
    for path in ("scripts/dm70_extract.py", "scripts/dm70_fresh_set.py", "scripts/acquire_youtube_asl.py"):
        for node in ast.walk(ast.parse((ROOT / path).read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
    assert forbidden(names) == []


def test_store_guard(tmp_path):
    plan = dict(clip_keys={"c1": ["acq/dm/c1.mp4", "x"]}, fleurs=[dict(video="v.mp4")])
    g = E.ExtractStore(DirectoryStore(tmp_path), plan)
    DirectoryStore(tmp_path).put(f"{F.R20}/lexical-miss-confirm/verdict.json", b"{}")
    DirectoryStore(tmp_path).put(f"{F.OUT_PREFIX}/inputs/dm70-fresh-v1-test.json", b"{}")
    for key in (f"{F.R20}/lexical-miss-confirm/verdict.json", f"{F.OUT_PREFIX}/inputs/dm70-fresh-v1-test.json", "acq/dm/c2.mp4",
                F.PROTECTED_SETS["c20"][0]):
        with pytest.raises(SystemExit):
            g.get(key)
    with pytest.raises(SystemExit):
        g.put(f"{F.OUT_PREFIX}/inputs/x.json", b"x")
    g.put(f"{E.EXT}/a.json", b"x")
    g.put(f"{E.EXT}/a.json", b"x")
    with pytest.raises(SystemExit):
        g.put(f"{E.EXT}/a.json", b"y")


class FakeState:
    def __init__(self, cov):
        import numpy as np
        self.cov, self.timestamps = cov, np.arange(10) / 24

    def save(self, path):
        Path(path).write_bytes(b"state")
        return hashlib.sha256(b"state").hexdigest()


@pytest.mark.parametrize("cov,status", [(0.49, "refused"), (0.5, "converted"), (0.97, "converted")])
def test_hand_presence_threshold(tmp_path, monkeypatch, cov, status):
    monkeypatch.setattr(E, "_X", dict(models={}, inference_method=lambda: "m", ARM_RECOVERY_METHOD="", extract_clip=lambda v, m, **k: "c",
                                      save_raw_landmarks=lambda c: b"raw", load_raw_landmarks=lambda r: r,
                                      canonical_from_landmarks=lambda *a, **k: (FakeState(cov), None), hand_coverage=lambda s: s.cov,
                                      face_stats=lambda s: (1.0, 0.0)))
    base = DirectoryStore(tmp_path)
    base.put("acq/c.mp4", b"video")
    store = E.ExtractStore(base, dict(clip_keys={"c": ["acq/c.mp4", hashlib.sha256(b"video").hexdigest()]}, fleurs=[]))
    job = dict(group="dm70", name="c", key="acq/c.mp4", sha256=hashlib.sha256(b"video").hexdigest())
    r = E.convert_job(job, store, "unused")
    assert r["status"] == status and r["hand_presence"] == cov and r["refused_by"] == (None if status == "converted" else "hand_presence")
    assert base.exists(f"{E.EXT}/states/dm70/c.npz") and base.exists(f"{E.EXT}/reports/dm70/c.json")
    assert E.convert_job(job, store, "unused")["resumed"] is True                     # resumes from the stored report


class PutLog(DirectoryStore):
    def __init__(self, root):
        super().__init__(root)
        self.puts = []

    def put(self, key, payload):
        self.puts.append(key)
        return super().put(key, payload)


def make_plan(n_eps=6, per=5):
    clips = [(f"{e * 10 + i:07d}-2022.3.{e + 1}.mp4", f"2022.3.{e + 1}") for e in range(n_eps) for i in range(per)]
    test = [[r["clip"], r["video"]] for r in F.order([dict(clip=c, video=v) for c, v in clips[:20]], F.SALT_TEST)]
    dev = [[r["clip"], r["video"]] for r in F.order([dict(clip=c, video=v) for c, v in clips[20:]], F.SALT_DEV)]
    return dict(kind="dm70-fresh-v1-extraction-plan", n_test=8, n_dev=5, k_max=5, salt_test=F.SALT_TEST, salt_dev=F.SALT_DEV,
                test=test, dev=dev, clip_keys={c[:-4]: [f"acq/{c}", "s"] for c, _ in clips},
                fleurs=[dict(id="devtest_document_0_sentence_0_signer_1", video="v.mp4", start=0.0, end=3.0)])


def test_loop_replaces_in_order_and_writes_done_last(tmp_path, monkeypatch):
    base = PutLog(tmp_path)
    monkeypatch.setattr(E, "FLEURS_FETCHED", ("syn/fetched.jsonl", hashlib.sha256(b'{"name": "v.mp4", "sha256": "f"}\n').hexdigest()))
    base.put("syn/fetched.jsonl", b'{"name": "v.mp4", "sha256": "f"}\n')
    plan = make_plan()
    store = E.ExtractStore(base, plan)
    store.allowed.add("syn/fetched.jsonl")
    first_test, _, st0 = E.current_draw(plan, frozenset())
    bad = set(first_test[:3])                                            # three drawn test clips fail hand presence
    calls = []

    def convert(jobs):
        calls.append([j["name"] for j in jobs])
        out = []
        for j in jobs:
            r = dict(status="refused", refused_by="hand_presence") if f"{j['name']}.mp4" in bad else dict(status="converted", refused_by=None)
            out.append(r)
        return out
    s = E.run(store, plan, convert, log=lambda *a, **k: None)
    test_rows = [dict(clip=c, video=v) for c, v in plan["test"]]
    want, st = F.draw_exact(test_rows, 8, F.SALT_TEST, frozenset(bad), 5)
    assert s["test"] == 8 and s["test_sha256"] == hashlib.sha256("\n".join(r["clip"] for r in want).encode()).hexdigest()
    assert s["refused"] == 3 and s["refused_by"] == {"extraction": 0, "hand_presence": 3}
    assert s["k_initial"] == st0["k_initial"] and s["k_raised"] == st["k_raised"]
    assert json.loads(base.get(f"{E.EXT}/refused.json")) == sorted(bad)
    assert base.puts[-1] == f"{E.EXT}/DONE.json"
    assert len(s["passes"]) >= 2 and s["passes"][0]["extracted"] == 8 + 5             # test + dev first, then replacements
    assert calls[-1] == ["devtest_document_0_sentence_0_signer_1"]                    # FLEURS after the DM70 loop
    flat = [n for c in calls[:-1] for n in c]
    assert len(flat) == len(set(flat))                                                # nothing extracted twice
