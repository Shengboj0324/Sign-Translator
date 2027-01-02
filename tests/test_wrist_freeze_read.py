"""The left-margin freeze read (scripts/wrist_freeze_read.py, runpod/fleet/wrist_freeze.sh, reports/wrist_freeze_rule.md): both stages
end to end through main() on a local store, through each verdict (stage A go, then stage B adopted); stage B refused before stage A's go;
the store guards of each stage; FL0.1 never a copy and its control; the draws decision; the verdict's rules; the job; mutants. No R2, no
GPU, no instrument: composition and reads are stand-ins, everything else is the read's own code."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "scripts" / "wrist_comp")]
import wrist_freeze_read as WF  # noqa: E402
import fresh_baseline_read as FB  # noqa: E402
import dm70_fresh_set as F  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import test_fresh_baseline_read as TFB  # noqa: E402
import test_lexical_miss_read as TX  # noqa: E402

small_concept_map = TFB.small_concept_map                      # autouse fixture of the lexical-miss tests
SOURCE = (ROOT / "scripts/wrist_freeze_read.py").read_text()
JOB = ROOT / WF.JOB_FILE
DEV_TEXTS = ["We eat rice.", "She said we will go home.", "The dog will eat rice.", "The big dog eats rice.", "We will cook rice.",
             "Children eat rice.", "We go home.", "The conference was big."]
WR = {"raw": {"pooled": 1.6, "left": 1.7, "right": 1.5}, "3hz": {"pooled": 1.2, "left": 1.3, "right": 1.1}}


REAL_DECLARED_TIME = WF.declared_time


@pytest.fixture(autouse=True)
def _restore_stage(monkeypatch):
    # the verdicts refuse a rule without its declaration line (review B1); the rule here is not declared, so these tests stand in a line
    monkeypatch.setattr(WF, "declared_time", lambda rule=None: "2026-12-30 00:00 UTC")
    yield
    WF.STAGE, WF._STAGE_A_GO = None, False


# ---- store guards --------------------------------------------------------------------------------------------------------------

TEST_KEY, DEV_KEY, FL_KEY = (F.FINAL_SETS[k][0] for k in ("dm70-fresh-v1-test", "dm70-fresh-v1-dev", "fleurs-devtest-fresh-v1"))


def test_stage_a_opens_the_dev_set_only():
    WF.configure("A")
    assert WF.allowed(DEV_KEY) and not WF.allowed(TEST_KEY) and not WF.allowed(FL_KEY)
    assert WF.allowed(f"{WF.PREFIXES['A']}/draws/x.json") and WF.allowed(WF.STAGE_A_VERDICT_KEY)
    assert not WF.allowed(f"{FB.EXT}/states/dm70/x.npz") and WF.allowed(f"{FB.EXT}/states/dm70/x.npz", frozenset({("dm70", "x")}))


def test_stage_b_opens_no_fresh_set_key_before_stage_a_says_go(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    WF.configure("B", inner)
    assert not WF.allowed(TEST_KEY) and not WF.allowed(FL_KEY) and not WF.allowed(DEV_KEY)
    for body, ok in ((dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=False, go=False, choice="no-go"), False),
                     (dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=True, go=True, choice="go"), False),
                     (dict(kind="other", stage="A", void=False, go=True, choice="go"), False),
                     (dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=False, go=True, choice="go"), False),   # no rule, no code
                     (dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=False, go=True, choice="go", declared_rule_sha256=WF.rule_sha256(),
                           code_digest=WF.code_digest()), True)):
        inner.put(WF.STAGE_A_VERDICT_KEY, json.dumps(body).encode())
        WF.configure("B", inner)
        assert WF.allowed(TEST_KEY) is ok and not WF.allowed(DEV_KEY)


def test_stage_a_verdict_go_checks_rule_and_code():
    raw = json.dumps(dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=False, go=True, choice="go", declared_rule_sha256="r",
                          code_digest="c")).encode()
    assert WF.stage_a_verdict_go(raw)[0] and WF.stage_a_verdict_go(raw, declared="r", digest="c")[0]
    assert not WF.stage_a_verdict_go(raw, declared="x")[0] and not WF.stage_a_verdict_go(raw, digest="x")[0]
    assert not WF.stage_a_verdict_go(None)[0] and not WF.stage_a_verdict_go(b"no")[0]


# ---- forms, copies, control ---------------------------------------------------------------------------------------------------

def test_freeze_is_v5_in_every_timing_field_and_never_a_copy():
    WF.configure("B")
    with WF.bound():
        rec = WF.timing_record("She said the community will cook rice.", TFB.RES, TFB.BUNDLE, "tstar")
        assert WF.check_timing(rec) == []
        assert {k: rec["forms"][WF.FREEZE][k] for k in WF.FREEZE_FIELDS} == {k: rec["forms"][WF.V5][k] for k in WF.FREEZE_FIELDS}
        bad = json.loads(json.dumps(rec))
        bad["forms"][WF.FREEZE]["frames"] += 1
        assert any("FL0.1: frames" in m for m in WF.check_timing(bad))
        assert WF.copy_source(rec, WF.FREEZE) is None
        same = dict(rec, forms=dict(rec["forms"], **{WF.V5: rec["forms"][WF.V4]}))
        assert WF.copy_source(same, WF.V5) == WF.V4 and WF.copy_source(same, WF.FREEZE) is None


def _row(fsha, vsha, held, variant=None, copied=None):
    return dict(id="x", forms={WF.FREEZE: dict(state_sha256=fsha, frozen_frames=held, variant=variant or WF.VARIANT, words=["go"],
                                                 copied_from=copied), WF.V5: dict(state_sha256=vsha)})


@pytest.mark.parametrize("row, miss", [
    (_row("a", "b", 3), None), (_row("a", "a", 0), None),
    (_row("a", "a", 3), "although the freeze held"), (_row("a", "b", 0), "differs from R+P+L's although"),
    (_row("a", "b", 3, copied=WF.V5), "is a copy"), (_row("a", "b", 3, variant={"trim": .2}), "not composed with the freeze")])
def test_the_control_tells_a_freeze_from_a_copy(monkeypatch, row, miss):
    monkeypatch.setattr(WF, "_MPR_CONTROL_ROWS", lambda *a, **k: [])
    misses = WF.control_rows(dict(rows=[row]), {}, {}, draw=221)
    assert (not misses) if miss is None else any(miss in m for m in misses)


def test_compose_reuses_a_state_only_under_the_variant(monkeypatch):
    import engine as ENG
    calls = []
    monkeypatch.setattr(WF, "_MPR_COMPOSE_AT", lambda b, r, st, words, groups, frames, margin, sample_id: (
        calls.append("base") or TFB_state(frames), dict(frames=frames, fit="fitted", cores=[frames], windows=[frames])))
    monkeypatch.setattr(ENG, "compose_variant", lambda b, r, st, words, groups, frames, variant, margin, sample_id: (
        calls.append("variant") or TFB_state(frames, 1.), dict(frames=frames, fit="fitted", cores=[frames], window_frames=[frames], frozen_frames=2)))
    import signtranslator.generation.composition_v2 as CV
    monkeypatch.setattr(CV, "finger_filter_state", lambda st, hz, order: st)
    WF.configure("A")
    x = dict(words=["go"], groups=[None], frames=12)
    out, rec = WF.compose_forms(None, None, None, [dict(forms={WF.V5: x, WF.FREEZE: dict(x)})],
                                dict(base_options=["--core-margin", "0.1"], finger=[5., 4]), None)
    assert calls == ["base", "variant"] and out[WF.FREEZE][0] is not out[WF.V5][0]
    assert rec[WF.FREEZE][0]["state_sha256"] != rec[WF.V5][0]["state_sha256"] and rec[WF.FREEZE][0]["frozen_frames"] == 2
    assert rec[WF.FREEZE][0]["variant"] == WF.VARIANT and rec[WF.V5][0]["variant"] is None


def TFB_state(frames, shift=0.):
    from tests.test_transition_model import random_state
    s = random_state(frames, seed=1)
    if shift:
        from dataclasses import replace
        c = s.channels["body"]
        s = replace(s, channels=dict(s.channels, body=replace(c, values=c.values * (1 + shift * 1e-3))))
    return s


# ---- stage B's draws ----------------------------------------------------------------------------------------------------------

def test_stage_b_is_pinned_to_15_draws_three_per_pod():
    assert WF.DRAWS_B == tuple(range(201, 216)) and max(len(WF.DRAWS_B[p::5]) for p in range(5)) == 3
    assert not set(WF.DRAWS_A) & set(WF.DRAWS_B)


# ---- end to end, both stages ---------------------------------------------------------------------------------------------------

def _env(tmp_path, monkeypatch, *, freeze_margin=-.005, freeze_wrist=-.15, a_go=True):
    """The baseline test's local store and stand-ins, plus the dev set, this read's composition stand-in (FL0.1 with its digests and
    frozen frames) and reads in which FL0.1's own likelihood is R+P+L's + ``freeze_margin`` and its pooled and left raw wrist readings are
    R+P+L's + ``freeze_wrist``."""
    e = TFB._e2e(tmp_path, monkeypatch)
    dev = [TFB.nat_record(i, t) for i, t in enumerate(DEV_TEXTS)]
    for r in dev:
        r["split"] = "dev"
    body = TFB.set_body(dev)
    e.inner.put(DEV_KEY, body)
    sets_a = {"natural": (DEV_KEY, hashlib.sha256(body).hexdigest(), len(dev))}
    monkeypatch.setattr(WF, "SETS_OF", {"A": sets_a, "B": dict(FB.SETS)})
    monkeypatch.setattr(WF, "check_declared", lambda sha_, rule=None: sha_)

    def compose(b, r, states, sentences, plan, template):
        forms_ = WF.FORMS_OF[WF.STAGE]
        forms, recs = {f: [] for f in forms_}, {f: [] for f in forms_}
        for s in sentences:
            for f in forms_:
                w = s["forms"][f]
                cores = MPR.plan_cores(w["weights"], w["groups"], s["gap_ratio"], w["frames"]) if w["words"] else []
                forms[f].append(dict(frames=w["frames"]))
                held = 3 if (f == WF.FREEZE and w["words"]) else 0
                recs[f].append(dict(frames=w["frames"], fit="fitted", cores=cores, windows=list(w["cores"]), words=list(w["words"]),
                                    groups=list(w["groups"]), empty=not w["words"], filtered=f != WF.OFFICIAL,
                                    variant=WF.VARIANT if f == WF.FREEZE else None,
                                    state_sha256=("f" if held else "v") + str(w["words"]), **({"frozen_frames": held} if f == WF.FREEZE else {})))
        return forms, recs
    monkeypatch.setattr(WF, "compose_forms", compose)
    env = dict(own=.2)

    def reads(st, forms, todo, txts, device, template, kinds):
        out = {f: [None] * len(txts) for f in forms}
        for f, idx in todo.items():
            for i in idx:
                own = {FB.V4: .3, FB.V5: .32, FB.OFFICIAL: .28, FB.REAL: .6, FB.BLANK: .2, "env": env["own"],
                       WF.FREEZE: .32 + freeze_margin}.get(f, .3)
                wr = {rate: {s: v + (freeze_wrist if f == WF.FREEZE and rate == "raw" and s in ("pooled", "left") else 0.)
                             for s, v in sides.items()} for rate, sides in WR.items()}
                out[f][i] = dict(hypothesis=" ".join(txts[i].lower().split()[:3 if f != FB.BLANK else 1]), own=own, deranged=own - .05, tokens=8,
                                 blank_own=.2, recall=.5 if f != FB.BLANK else 0., recall_mismatched=.1 if f != FB.BLANK else 0.,
                                 wrist=wr, **({"frames": forms[f][i]["frames"]} if isinstance(forms[f][i], dict) else {}))
        return out
    monkeypatch.setattr(FB, "read_subsets", reads)

    def main(*argv):
        return WF.main(list(argv) + ["--store", "dir:unused"])
    return types.SimpleNamespace(**dict(vars(e), main=main, env=env))


def _stage(e, w, stage, capsys, declared):
    """One stage's whole job, as runpod/fleet/wrist_freeze.sh runs it: inputs, smoke, (B) the draws decision, entries, plan, every pod's
    preflight, start, draws, controls, uploads, (B) the reference, the verdict and its upload."""
    D = WF.PREFIXES[stage]
    smoke_draw = WF.SMOKE_DRAW[stage]
    sha = hashlib.sha256(b"{}").hexdigest()
    assert e.main("--stage", stage, "inputs", "--expect-gpu", "NVIDIA_L40S", "--set-file", str(w / f"set{stage}.json")) == 0
    sm = w / f"smoke{stage}"
    sm.mkdir()
    assert e.main("--stage", stage, "smoke-check", "--output-file", str(sm / "sc.json")) == 0
    assert e.main("--stage", stage, "entries", "--smoke", "--output-file", str(sm / "entries.json"), "--extra-file", str(sm / "extra.json")) == 0
    e.extra_lists["smoke"] = sorted(json.loads((sm / "extra.json").read_text())["entries"])
    assert e.main("--stage", stage, "plan", "--smoke", "--output-file", str(sm / "plan.json")) == 0
    xs = f"{D}/smoke/cache-draw{smoke_draw}/index.json"
    e.inner.put(xs, b"{}")
    assert e.main("--stage", stage, "run-draw", "--draw", str(smoke_draw), "--plan", str(sm / "plan.json"), "--entries", str(sm / "entries.json"),
                  "--extra-cache-key", xs, "--extra-cache-sha256", sha, "--output-dir", str(sm / f"draw{smoke_draw}"), "--device", "cpu", "--smoke") == 0
    assert e.main("--stage", stage, "control", "--draw", str(smoke_draw), "--plan", str(sm / "plan.json"), "--entries", str(sm / "entries.json"),
                  "--dir", str(sm / f"draw{smoke_draw}"), "--output-file", str(sm / f"draw{smoke_draw}" / "control.json"), "--smoke") == 0
    assert json.loads((sm / f"draw{smoke_draw}" / "control.json").read_text())["reproduced"] is True
    E = w / f"inputs{stage}"
    E.mkdir()
    assert e.main("--stage", stage, "entries", "--output-file", str(E / "entries.json"), "--extra-file", str(E / "extra.json"), "--store-key",
                  f"{D}/inputs/entries.json", "--extra-key", f"{D}/inputs/extra.json") == 0
    entries = json.loads((E / "entries.json").read_text())
    assert all(WF.FREEZE in s["forms"] for s in entries["sentences"])
    e.extra_lists["read"] = sorted(json.loads((E / "extra.json").read_text())["entries"])
    e.extra_lists["read_sha"] = hashlib.sha256((E / "extra.json").read_bytes()).hexdigest()
    assert e.main("--stage", stage, "plan", "--output-file", str(E / "plan.json"), "--store-key", f"{D}/inputs/plan.json") == 0
    plan = json.loads((E / "plan.json").read_text())
    draws = list(WF.DRAWS_A if stage == "A" else WF.DRAWS_B)
    assert plan["draws"] == draws and plan["forms"] == list(WF.FORMS_OF[stage]) and plan["stage"] == stage and plan["variant"] == WF.VARIANT
    capsys.readouterr()
    for pod in range(5):
        run = f"20261230T00000{pod}Zp{pod}"
        out = w / f"{stage}{run}"
        out.mkdir()
        assert e.main("--stage", stage, "preflight", "--declared-sha", declared, "--prefix", D, "--pod", str(pod), "--out-dir", str(out),
                      "--todo-file", str(w / f"todo{stage}{pod}")) == 0
        todo = [int(x) for x in (w / f"todo{stage}{pod}").read_text().split()]
        assert todo == draws[pod::5]
        assert e.main("--stage", stage, "start", "--prefix", D, "--run", run, "--out-dir", str(out)) == 0
        for k in todo:
            assert e.main("--stage", stage, "others", "--prefix", D, "--run", run) == 0
            assert e.main("--stage", stage, "extra-prefix", "--draw", str(k)) == 0
            folder = capsys.readouterr().out.strip().splitlines()[-1]
            e.inner.put(f"{folder}/index.json", b"{}")
            assert e.main("--stage", stage, "run-draw", "--draw", str(k), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"),
                          "--extra-cache-key", f"{folder}/index.json", "--extra-cache-sha256", sha, "--output-dir", str(out / f"draw{k}"),
                          "--device", "cpu") == 0
            assert e.main("--stage", stage, "control", "--draw", str(k), "--plan", str(E / "plan.json"), "--entries", str(E / "entries.json"),
                          "--dir", str(out / f"draw{k}"), "--output-file", str(out / f"draw{k}" / "control.json"), "--void-prefix", f"{D}/void") == 0
            assert e.main("--stage", stage, "upload", "--out-dir", str(out / f"draw{k}"), "--prefix", f"{D}/draws/draw{k}") == 0
    if stage == "B":
        assert e.main("--stage", "B", "reference-start", "--run", "20261230T020000Z") == 0
        assert e.main("--stage", "B", "run-reference", "--declared-sha", declared, "--output-dir", str(w / "ref"), "--device", "cpu") == 0
        assert e.main("--stage", "B", "upload", "--out-dir", str(w / "ref"), "--prefix", f"{D}/reference") == 0
    v = w / f"verdict{stage}"
    v.mkdir()
    code = e.main("--stage", stage, "verdict", "--declared-sha", declared, "--output-file", str(v / "verdict.json"))
    body = json.loads((v / "verdict.json").read_text())
    assert e.main("--stage", stage, "upload", "--out-dir", str(v), "--prefix", D) == 0
    with pytest.raises(SystemExit, match="write-once"):
        e.main("--stage", stage, "verdict", "--declared-sha", declared, "--output-file", str(w / f"again{stage}.json"))
    assert MPR.PREFIX.endswith("/meaning-pack-read") and FB.PREFIX.endswith("/fresh-baseline-read") and FB.FORMS == WF.FB_FORMS
    return code, body


def run_both(tmp_path, monkeypatch, capsys, **kw):
    e = _env(tmp_path, monkeypatch, **kw)
    declared = hashlib.sha256(WF.RULE.read_bytes()).hexdigest()
    w = tmp_path / "w"
    w.mkdir()
    # stage B refuses before stage A's verdict: its inputs, its go check, and its store (no test-set key)
    with pytest.raises(SystemExit, match="stage B refuses"):
        e.main("--stage", "B", "inputs", "--expect-gpu", "NVIDIA_L40S", "--set-file", str(w / "x.json"))
    assert e.main("--stage", "B", "stage-a-go") == 1
    with pytest.raises(SystemExit):
        e.main("--stage", "B", "exists", "--key", TEST_KEY)
    code_a, a = _stage(e, w, "A", capsys, declared)
    TX.check_sampling_refusal(e.sampling, lambda: e.main("--stage", "A", "plan", "--smoke", "--output-file", str(w / "refused.json")))
    if not a.get("go"):
        return e, (code_a, a), None
    assert e.main("--stage", "B", "stage-a-go", "--declared-sha", declared) == 0
    return e, (code_a, a), _stage(e, w, "B", capsys, declared)


def test_both_stages_end_to_end_go_then_adopted(tmp_path, monkeypatch, capsys):
    e, (code_a, a), (code_b, b) = run_both(tmp_path, monkeypatch, capsys)
    assert code_a == 0 and a["void"] is False and a["go"] is True and a["choice"] == "go" and a["sentences"] == len(DEV_TEXTS)
    assert a["figures"]["margin"]["difference"] == pytest.approx(-.005, abs=1e-9)
    assert a["figures"]["wrist"]["raw"]["left"]["difference"] == pytest.approx(-.15, abs=1e-9)
    assert a["figures"]["wrist"]["raw"]["right"]["difference"] == pytest.approx(0., abs=1e-12)
    assert code_b == 0 and b["void"] is False and b["adopted"] is True and b["superior"] is False and b["decision"] == [WF.FREEZE, WF.V5]
    assert b["checks"] == {k: True for k in b["checks"]} and b["stage_a"]["key"] == WF.STAGE_A_VERDICT_KEY
    assert b["baseline"]["kind"] == f"{WF.PROBE}-report" and b["baseline"]["void"] is False and b["baseline"]["adopts"] is None
    assert b["ledger_row"]["arm_level"]["left"] == pytest.approx(1.55)


def test_stage_a_says_no_go_when_the_margin_falls_and_stage_b_never_runs(tmp_path, monkeypatch, capsys):
    e, (code_a, a), b = run_both(tmp_path, monkeypatch, capsys, freeze_margin=-.03)
    assert code_a == 0 and a["go"] is False and a["choice"] == "no-go" and a["checks"]["margin"] is False and b is None
    assert e.main("--stage", "B", "stage-a-go") == 1
    with pytest.raises(SystemExit, match="stage B refuses"):
        e.main("--stage", "B", "inputs", "--expect-gpu", "NVIDIA_L40S", "--set-file", str(tmp_path / "x.json"))


def test_stage_a_says_no_go_when_the_wrist_does_not_fall(tmp_path, monkeypatch, capsys):
    _, (_, a), b = run_both(tmp_path, monkeypatch, capsys, freeze_wrist=-.01)
    assert a["go"] is False and a["checks"]["wrist_left"] is False and a["checks"]["wrist_pooled"] is False and b is None


# ---- the verdict's rule on synthetic draws -------------------------------------------------------------------------------------

def _shards(stage, n=12, *, margin=-.005, wrist=-.15, spot=0., specific=0., draw_sd=.002, seed=0, wrist_sd=0., spot_sd=0.):
    rng = np.random.default_rng(seed)
    w_noise = np.random.default_rng(seed + 1).normal(0, wrist_sd, n) if wrist_sd else np.zeros(n)
    s_noise = np.random.default_rng(seed + 2).normal(0, spot_sd, n) if spot_sd else np.zeros(n)
    records = [dict(id=f"n{i}", text=TFB.NAT_TEXTS[i % len(TFB.NAT_TEXTS)], video=f"e{i // 3}", stratum="natural") for i in range(n)]
    shards = {}
    for k in WF.stage_draws():
        d = rng.normal(0, draw_sd)
        rows = []
        for i, r in enumerate(records):
            base = .3 + .01 * (i % 4) + rng.normal(0, .002)
            forms = {}
            for f in WF.FORMS_OF[stage]:
                fz = f == WF.FREEZE
                own = base + ((margin + d) if fz else 0.)
                wr = {rate: {s: v + ((wrist + w_noise[i]) if fz and rate == "raw" and s in ("pooled", "left") else 0.) for s, v in sides.items()}
                      for rate, sides in WR.items()}
                forms[f] = dict(words=["go"], groups=[None], frames=100, own=own, deranged=own - .05 - (specific if fz else 0.), blank_own=.2,
                                tokens=8, recall=.5 + ((spot + s_noise[i]) if fz else 0.), recall_mismatched=.1, wrist=wr, hypothesis="we eat rice")
            rows.append(dict(id=r["id"], stratum="natural", official_frames=100, forms=forms))
        shards[k] = dict(rows=rows, plan_sha256="P")
    controls = {k: dict(reproduced=True, rule_sha256="D" * 64, code_digest=WF.code_digest(), plan_sha256="P") for k in shards}
    return shards, controls, records


def _verdict(stage, monkeypatch, *, a_go=True, **kw):
    monkeypatch.setattr(WF, "SETS_OF", {"A": {"natural": ("k", "s", 12)}, "B": {"natural": ("k", "s", 12)}})
    monkeypatch.setattr(WF, "STRATA_OF", {"A": ("natural",), "B": ("natural",)})
    WF.configure(stage)
    shards, controls, records = _shards(stage, **kw)
    raw = json.dumps(dict(kind=f"{WF.PROBE}-stage-a-verdict", stage="A", void=False, go=a_go, choice="go" if a_go else "no-go",
                          declared_rule_sha256="D" * 64, code_digest=WF.code_digest())).encode()
    with WF.bound():
        return WF.verdict(dict(_sha256="P"), shards, controls, records, declared="D" * 64, entries={}, boot=300, stage_a_raw=raw)


def test_stage_b_adopts_a_non_inferior_lowering_freeze(monkeypatch):
    v = _verdict("B", monkeypatch)
    assert v["adopted"] is True and v["checks"]["primary_non_inferior"] and v["checks"]["wrist_aim_left"]
    assert v["figures"]["wrist_guard"]["holds"] is True and v["baseline"]["reported"] is False


@pytest.mark.parametrize("kw, failed", [(dict(margin=-.04), "primary_non_inferior"), (dict(wrist=-.005), "wrist_aim_left"),
                                         (dict(spot=-.08), "spotting"), (dict(specific=-.05), "specific")])
def test_stage_b_refuses_adoption_on_each_bar(monkeypatch, kw, failed):
    v = _verdict("B", monkeypatch, **kw)
    assert v["adopted"] is False and v["checks"][failed] is False and failed in v["outcome"]


def test_stage_b_has_no_verdict_without_stage_a_go(monkeypatch):
    with pytest.raises(SystemExit, match="no-go"):
        _verdict("B", monkeypatch, a_go=False)


def test_the_verdict_refuses_another_rule_and_a_missing_draw(monkeypatch):
    monkeypatch.setattr(WF, "SETS_OF", {"A": {"natural": ("k", "s", 12)}, "B": {"natural": ("k", "s", 12)}})
    monkeypatch.setattr(WF, "STRATA_OF", {"A": ("natural",), "B": ("natural",)})
    WF.configure("A")
    shards, controls, records = _shards("A")
    with WF.bound():
        bad = {**controls, 221: dict(controls[221], rule_sha256="E" * 64)}
        with pytest.raises(SystemExit, match="another rule"):
            WF.verdict(dict(_sha256="P"), shards, bad, records, declared="D" * 64, entries={}, boot=100)
        part = {k: v for k, v in shards.items() if k != 228}
        with pytest.raises(SystemExit, match="not final"):
            WF.verdict(dict(_sha256="P"), part, {k: controls[k] for k in part}, records, declared="D" * 64, entries={}, boot=100)


# ---- the rule and the job --------------------------------------------------------------------------------------------------------

def test_the_rule_is_redeclared_after_the_erratum_and_names_its_constants(monkeypatch):
    monkeypatch.setattr(WF, "declared_time", REAL_DECLARED_TIME)
    sha = hashlib.sha256(WF.RULE.read_bytes()).hexdigest()
    assert WF.check_declared(sha) == sha and WF.declared_time() == "2026-12-30 00:40 UTC"
    assert "## 0. Erratum" in WF.RULE.read_text() and "c2f0f8b" in WF.RULE.read_text() and "00:19 UTC is superseded" in WF.RULE.read_text()
    head = WF.RULE.read_text()[:4000]
    assert "draft" not in head.lower() and "NOT YET DECLARED" not in head
    text = WF.RULE.read_text()
    for needle in ("−0.015", "−0.50", "−0.02", "221–228", "201–215", "36,000 s", "BUNDLE=", "GPU_STRICT=1", "stage-a-go"):
        assert needle in text, needle


def test_the_job_parses_and_gates_stage_b_on_stage_a():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    assert "FB_" not in job and "WRIST-FREEZE-DONE" in job
    assert job.index("run stage-a-go") < job.index("run inputs")                     # the gate comes before any store read
    assert "draws-decision" not in job and "DECISION_WAIT" not in job                 # no pod waits on another (review N2/N3)
    assert 'if [ "$STAGE" = B ]; then RUN_TIMEOUT=${RUN_TIMEOUT:-36000}' in job
    assert 36000 >= 1.4 * WF.STAGE_B_READS_PER_DRAW * 2.6                              # review B2: the slow end, with loading
    assert "quiet \"run-draw$k-$RUN\"" in job                                           # the draw's figures go to the pod's disk only


# ---- mutants of the read's own logic -------------------------------------------------------------------------------------------

MUTANTS = [
    ("variant dropped from the reuse key", "key = (WC.variant_key(x[\"words\"], x[\"groups\"], x[\"frames\"], variant), filtered)",
     "key = (WC.variant_key(x[\"words\"], x[\"groups\"], x[\"frames\"], None), filtered)"),
    ("freeze copied like the baseline's forms", "    if form == FREEZE:\n        return None\n", ""),
    ("stage B's fresh sets open without stage A", "        if not _STAGE_A_GO:\n            return False\n", ""),
    ("stage A opens the test set", "            return SG.allowed(key, \"A\", names=names)", "            return True"),
    ("the margin bar ignored", "checks = dict(primary_non_inferior=fig[\"margin\"][\"lower_adjusted\"] > -NI_MARGIN,",
     "checks = dict(primary_non_inferior=True,"),
    ("the wrist aim on the lower bound", "**{f\"wrist_aim_{s}\": raw[s][\"upper\"] < -WRIST_DELTA[s] for s in AIM_SIDES})",
     "**{f\"wrist_aim_{s}\": raw[s][\"lower\"] < -WRIST_DELTA[s] for s in AIM_SIDES})"),
    ("stage A's no-go ignored", "    if v.get(\"choice\") != \"go\" or v.get(\"go\") is not True:", "    if False:"),
    ("the declaration line not required", "    if declared_time(rule) is None:\n        raise SystemExit(f\"{rule or RULE} has no",
     "    if False:\n        raise SystemExit(f\"{rule or RULE} has no"),
    ("the listed exemption dropped", "    if key in _LISTED_EXEMPT:", "    if False:"),
    ("any c00 key exempted", 'return hits == ["/c00"] and low.count("/c00") == 1 and name.startswith("c00") and "/states/" in low',
     'return "/c00" in low'),
    ("configure opens on a go of any rule or code", "stage_a_verdict_go(raw, declared=rule_sha256(), digest=code_digest())[0]",
     "stage_a_verdict_go(raw)[0]"),
    ("the copy check dropped", "        if same and held:", "        if False:"),
    ("the spotting guard on the point", "spotting=fig[\"spotting\"][\"ci95\"][0] > SPOT_FLOOR,", "spotting=fig[\"spotting\"][\"difference\"] > SPOT_FLOOR,"),
]


def module_from(source: str):
    mod = types.ModuleType("wrist_freeze_read_mutant")
    mod.__file__ = str(ROOT / "scripts/wrist_freeze_read.py")
    exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return mod


def battery(mod, monkeypatch) -> bool:
    """A quick battery of the rules each mutant breaks (the full suite above kills them too; this one runs per mutant)."""
    try:
        WFm = mod
        WFm.configure("B")
        if WFm.allowed(TEST_KEY):
            return False
        WFm.configure("A")
        if WFm.allowed(TEST_KEY):
            return False
        if WFm.c00_collision("acquisition/x/how2sign/c00/states/a.npz") or not WFm.c00_collision(A10_C00):
            return False
        WFm._LISTED_EXEMPT = frozenset({A10_C00})
        WFm.STAGE = "A"
        if not WFm.allowed(A10_C00):
            return False
        WFm.configure("B")
        x = dict(words=["go"], groups=[None], frames=10)
        with WFm.bound():
            if WFm.copy_source(dict(forms={WFm.V4: x, WFm.V5: dict(x), WFm.OFFICIAL: dict(x), WFm.FREEZE: dict(x)}), WFm.FREEZE) is not None:
                return False
        if WFm.stage_a_verdict_go(json.dumps(dict(kind=f"{WFm.PROBE}-stage-a-verdict", stage="A", void=False, go=False, choice="no-go")).encode())[0]:
            return False
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            from signtranslator.data.text_motion_dataset import DirectoryStore
            inner = DirectoryStore(Path(d))
            inner.put(WFm.STAGE_A_VERDICT_KEY, json.dumps(dict(kind=f"{WFm.PROBE}-stage-a-verdict", stage="A", void=False, go=True,
                                                               choice="go", declared_rule_sha256="E" * 64, code_digest="x")).encode())
            WFm.configure("B", inner)
            if WFm.allowed(TEST_KEY):
                return False
            rule = Path(d) / "rule.md"
            undeclared = "\n".join(l for l in WFm.RULE.read_text().splitlines() if not WFm.MPR.DECLARED_LINE.match(l)) + "\n"
            rule.write_text(undeclared.replace("NOT YET DECLARED", "awaiting its declaration"))   # no declaration line: refused
            try:
                WFm.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest(), rule=rule)
                return False
            except SystemExit:
                pass
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(WFm, "_MPR_CONTROL_ROWS", lambda *a, **k: [])
            if not WFm.control_rows(dict(rows=[_row("a", "a", 3)]), {}, {}, draw=221):
                return False
        import signtranslator.generation.wrist_composition as WC
        if "variant" not in SOURCE or WC.variant_key(["a"], [None], 1, None) == WC.variant_key(["a"], [None], 1, WFm.VARIANT):
            return False
        src = Path(WFm.__file__).read_text()
        del src
        for kw, key in ((dict(margin=-.04), "primary_non_inferior"), (dict(wrist=-.005), "wrist_aim_left"), (dict(spot=-.08), "spotting"),
                        (dict(wrist=-.03, wrist_sd=.06), "wrist_aim_left"), (dict(spot=-.012, spot_sd=.08), "spotting")):
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(WFm, "SETS_OF", {"A": {"natural": ("k", "s", 12)}, "B": {"natural": ("k", "s", 12)}})
                mp.setattr(WFm, "STRATA_OF", {"A": ("natural",), "B": ("natural",)})
                WFm.configure("B")
                shards, controls, records = _shards("B", **kw)
                for c in controls.values():
                    c["code_digest"] = WFm.code_digest()
                raw = json.dumps(dict(kind=f"{WFm.PROBE}-stage-a-verdict", stage="A", void=False, go=True, choice="go",
                                      declared_rule_sha256="D" * 64, code_digest=WFm.code_digest())).encode()
                mp.setattr(WFm, "declared_time", lambda rule=None: "2026-12-30 00:00 UTC")
                with WFm.bound():
                    v = WFm.verdict(dict(_sha256="P"), shards, controls, records, declared="D" * 64, entries={}, boot=300, stage_a_raw=raw)
                if v["adopted"] or v["checks"][key]:
                    return False
        return True
    except Exception:
        return False
    finally:
        mod.STAGE, mod._STAGE_A_GO = None, False


def test_the_battery_holds_on_the_code(monkeypatch):
    assert battery(module_from(SOURCE), monkeypatch)


@pytest.mark.parametrize("name, old, new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_every_mutant_is_killed(name, old, new, monkeypatch):
    assert SOURCE.count(old) == 1, name
    mutant = SOURCE.replace(old, new)
    killed = not battery(module_from(mutant), monkeypatch)
    if name in ("variant dropped from the reuse key",):              # composition: killed by the compose test on the mutant
        mod = module_from(mutant)
        with pytest.MonkeyPatch.context() as mp:
            import engine as ENG
            mp.setattr(mod, "_MPR_COMPOSE_AT", lambda b, r, st, words, groups, frames, margin, sample_id: (
                TFB_state(frames), dict(frames=frames, fit="fitted", cores=[frames], windows=[frames])))
            mp.setattr(ENG, "compose_variant", lambda *a, **k: (TFB_state(12, 1.), dict(frames=12, fit="fitted", cores=[12],
                                                                                          window_frames=[12], frozen_frames=2)))
            import signtranslator.generation.composition_v2 as CV
            mp.setattr(CV, "finger_filter_state", lambda st, hz, order: st)
            mod.configure("A")
            x = dict(words=["go"], groups=[None], frames=12)
            _, rec = mod.compose_forms(None, None, None, [dict(forms={mod.V5: x, mod.FREEZE: dict(x)})],
                                       dict(base_options=["--core-margin", "0.1"], finger=[5., 4]), None)
            killed = killed or rec[mod.FREEZE][0]["state_sha256"] == rec[mod.V5][0]["state_sha256"]
            mod.STAGE = None
    assert killed, name


def test_the_committed_dry_run_agrees_with_the_code():
    d = json.loads((ROOT / "reports/wrist_freeze_dry_run.json").read_text())
    a, b = d["stage_a"], d["stage_b"]
    assert a["sets"]["natural"]["records"] == WF.N_DEV == 927 and a["clusters"]["natural"] == 48 and a["timing_misses"] == 0
    assert a["reads_per_draw"] == {WF.V5: 927, WF.FREEZE: 927} and a["stored_caches_complete"] == len(WF.DRAWS_A)
    assert b["reads_total"] == WF.STAGE_B_READS_PER_DRAW and b["extra"] == WF.STAGE_B_EXTRA_ENTRIES and b["timing_misses"] == 0
    assert b["stage_b_gate"].startswith("closed") and b["clusters"] == {"natural": 230, "fleurs": 165}
    assert b["reads_per_draw"][WF.FREEZE] == 2450 and b["stored_caches_complete"] == len(WF.DRAWS_B) == 15


@pytest.mark.parametrize("stage", ["A", "B"])
def test_the_verdict_refuses_a_rule_without_its_declaration_line(monkeypatch, stage):
    monkeypatch.setattr(WF, "declared_time", lambda rule=None: None)
    with pytest.raises(SystemExit, match="declaration line"):
        _verdict(stage, monkeypatch)


# ---- the erratum of 2026-12-30: listed word states whose hash names start with c00 ---------------------------------------------

A10_C00 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a/cache-w14b-r10/states/c006c7e3ab14d686f635-s11.npz"
A10_OK = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a/cache-w14b-r10/states/0a1b2c3d4e5f60718293-s4.npz"


def _r2_like_store(tmp_path, monkeypatch):
    """A local store laid out like R2 where the smoke reads: a10's cache index at its key, listing two chosen word states (one whose hash
    name starts with c00, as 'black''s does on R2), both stored as real state files; the index pinned by its bytes."""
    from signtranslator.data.text_motion_dataset import DirectoryStore
    import stacked_read as S
    from tests.test_transition_model import random_state
    inner = DirectoryStore(tmp_path / "r2")
    rows = []
    for entry, key in (("black", A10_C00), ("go", A10_OK)):
        st = random_state(12, seed=len(rows))
        local = tmp_path / f"x{len(rows)}.npz"
        sha = st.save(local)
        inner.put(key, local.read_bytes())
        rows.append(dict(entry=entry, chosen={"16": dict(state_key=key, state_sha256=sha)}))
    index = json.dumps(dict(entries=rows)).encode()
    inner.put(S.A10_CACHE[0], index)
    monkeypatch.setattr(S, "A10_CACHE", (S.A10_CACHE[0], hashlib.sha256(index).hexdigest()))
    return inner


def test_c00_collision_names_only_hash_named_word_states():
    assert WF.c00_collision(A10_C00) and not WF.c00_collision(A10_OK)
    assert not WF.c00_collision("acquisition/x/how2sign/c00/states/a.npz")            # the c00 test signer's own folder
    assert not WF.c00_collision("acquisition/x/how2sign_test/states/c00aa.npz")        # another refused word too
    assert not WF.c00_collision("acquisition/x/caches/c00aa-index.json")              # not a state


@pytest.mark.parametrize("stage", ["A", "B"])
def test_the_smoke_reads_a10s_listed_states_through_the_stage_guard(tmp_path, monkeypatch, stage):
    """The gap the dry run missed: the smoke's reproduction check loads every state a10's cache lists, through this read's guarded store.
    Before the erratum the refused-word check stopped it at 'black''s c00... state (every pod, both stages)."""
    import stacked_read as S
    import timing_floor_cap_read as TFC
    inner = _r2_like_store(tmp_path, monkeypatch)
    monkeypatch.setattr(FB, "open_store", lambda spec, mode="read": FB.Store(inner, mode))
    loaded = []

    def smoke(args):                                       # the reproduction check's store reads, as stacked_read.run_smoke_check makes them
        states, _ = S.load_cache_states(S.open_store(args.store), *S.A10_CACHE)
        loaded.extend(sorted(states))
        return 0
    monkeypatch.setattr(S, "run_smoke_check", smoke)
    monkeypatch.setattr(TFC, "run_smoke_check", TFC.run_smoke_check)
    assert WF.main(["--stage", stage, "smoke-check", "--output-file", str(tmp_path / "sc.json"), "--store", "dir:unused"]) == 0
    assert loaded == ["black", "go"] and A10_C00 in WF._LISTED_EXEMPT
    WF.configure(stage, inner)
    assert WF.allowed(A10_C00) and not WF.allowed("acquisition/x/how2sign/c00/states/a.npz")
    assert not WF.allowed(A10_C00.replace("c006c7e3ab14d686f635", "c00ffffffffffffffff0"))     # an unlisted c00 state stays refused


def test_a_listed_index_off_its_pin_refuses(tmp_path, monkeypatch):
    import stacked_read as S
    inner = _r2_like_store(tmp_path, monkeypatch)
    monkeypatch.setattr(S, "A10_CACHE", (S.A10_CACHE[0], "0" * 64))
    with pytest.raises(SystemExit, match="pinned index"):
        WF.configure("A", inner)


def test_the_adopted_state_pins_this_rule_file_and_the_stored_verdict():
    """After stage B's verdict (2026-12-30 22:21 UTC, adopted, non-inferior): rc_translate pins this rule file's SHA-256 and the verdict's;
    the declared rule file must never change again (its SHA-256 is the switch's), and rc0 names candidate v6."""
    import scripts.rc_translate as rc
    assert hashlib.sha256(WF.RULE.read_bytes()).hexdigest() == rc.WF_RULE_SHA256 == "8eb6f61f1a295e7aa9492e1578047fd2b56787428c73c51ef7b73a10a94ab43c"
    assert rc.WF_VERDICT_SHA256 == "788e74034ef8d37578b848442bfede0953bb4f51641a3251735adc25a32814a2"
    assert rc.WF_VERDICT_KEY == f"{WF.PREFIXES['B']}/verdict.json" and rc.WF_VERDICT_KIND == f"{WF.PROBE}-stage-b-verdict"
    assert list(rc.WF_DECISION) == list(WF.DECISION) and rc.WF_VARIANT == WF.VARIANT and rc.CONFIG_ALIASES["rc0"] == rc.CANDIDATE_V6
