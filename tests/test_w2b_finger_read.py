"""W2(b) finger-filter read (scripts/w2b_finger_read.py, runpod/fleet/w2b_finger_read.sh, reports/w2b_finger_rule.md): the rule gate, the base
arm chosen from W5's verdict, the non-rater set, the per-draw control (a miss voids), every condition of the verdict and its Bonferroni level,
the E-first adoption, the void reasons, first read stands and the start markers, the upload order, mutants of the decision code, and the job's
guards run with stand-ins for python, uv, timeout and df. No R2, no GPU, no instrument."""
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
sys.path.insert(0, str(ROOT / "scripts"))
import w2b_finger_read as X  # noqa: E402

JOB = ROOT / "runpod/fleet/w2b_finger_read.sh"
SOURCE = (ROOT / "scripts/w2b_finger_read.py").read_text()
PLACE = dict(gpu="NVIDIA L40S", python="3.12")
DIGEST = "d" * 64
DECLARED = "a" * 64


# ---- the rule -------------------------------------------------------------------------------------------------------------------

def test_a_read_needs_the_declared_rule(tmp_path):
    with pytest.raises(SystemExit, match="W2B_DECLARED"):
        X.check_declared(None)
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n\nStatus: not yet declared.\n")
    with pytest.raises(SystemExit, match="not yet declared"):
        X.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest(), rule=rule)
    rule.write_text("# rule\n**Declared 2026-12-21 20:00 UTC**\n")
    with pytest.raises(SystemExit, match="not the declared"):
        X.check_declared("0" * 64, rule=rule)
    assert X.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest(), rule=rule) == hashlib.sha256(rule.read_bytes()).hexdigest()


def test_the_committed_rule_is_declared_or_not_yet_and_names_its_figures():
    text = X.RULE.read_text()
    head = text[:4000]
    sha = hashlib.sha256(text.encode()).hexdigest()
    assert "draft" not in head.lower()
    if "\nStatus: not yet declared.\n" in head:                     # before the declaration: a full read refuses
        assert X.declared_time(X.RULE) is None
        with pytest.raises(SystemExit, match="not yet declared"):
            X.check_declared(sha)
    else:                                                           # after it: exactly one stamp, accepted only with its own SHA
        assert "not yet declared" not in head.lower() and len(X.DECLARED_LINE.findall(head)) == 1
        assert X.check_declared(sha) == sha
        with pytest.raises(SystemExit):
            X.check_declared("0" * 64)
    assert X.SET_SHA in text and "49ce09bc" in text and X.W5_DECLARED.startswith("49ce09bc")
    for figure in ("−0.015 nats", "0.025/2", "−0.02", "0.85", "5 Hz, 4th order", "1.9 Hz, 1st order", "9 to 32", "1e-3", "10,000"):
        assert figure in text, figure
    for arm, (est, lo, hi) in X.TWO_VIEW.items():
        if arm != "raw":
            assert f"{est:.4f} [{lo:.4f}, {hi:.4f}]" in text
    assert "Both eligible: E" in text


def test_the_constants_are_the_rules_and_w5s():
    assert (X.LIKELIHOOD_MARGIN, X.SPECIFIC_MARGIN, X.SPOT_FLOOR, X.SPEED_RATIO_CAP, X.ALPHA, X.BOOT) == (.015, .015, -.02, .85, .025, 10000)
    assert X.FILTERS == {"E": (5.0, 4), "W": (1.9, 1)} and X.PREFERENCE == ("E", "W")
    from signtranslator.generation.composition_v2 import FINGER_FILTER_EDGE, FINGER_FILTER_W2B
    assert X.FILTERS["E"] == FINGER_FILTER_EDGE and X.FILTERS["W"] == FINGER_FILTER_W2B
    w5 = (ROOT / "runpod/fleet/w5_variants.sh").read_text()
    assert f'W5_DECLARED="{X.W5_DECLARED}"' in w5
    for name, options in X.ARMS.items():
        assert f"arm $K {name} {' '.join(options)}" in w5
    assert X.DRAWS == tuple(range(9, 33)) and sorted(X.PODS[0] + X.PODS[1]) == list(X.DRAWS)
    job = JOB.read_text()
    assert f"SETSHA={X.SET_SHA}" in job and "--finger-filter-report 5,4 --finger-filter-report 1.9,1" in job
    assert [X.fingers_form(n) for n in ("E", "W")] == ["core_crossfade@fingers-5-4", "core_crossfade@fingers-1.9-1"]


# ---- the base arm ----------------------------------------------------------------------------------------------------------------

def w5(**kw):
    return {**dict(kind="w5-variant-verdict", declared=X.W5_DECLARED, void=False, adopted=None), **kw}


@pytest.mark.parametrize("verdict,arm", [(w5(), "official"), (w5(adopted="v1"), "v1"), (w5(adopted="v3"), "v3"),
                                         (dict(w5(adopted="v2"), void=True), "official")])
def test_the_base_arm_is_w5s_adopted_arm_else_official(verdict, arm):
    assert X.base_arm(verdict) == arm


@pytest.mark.parametrize("verdict,why", [(None, "not stored"), (dict(w5(), declared="0" * 40), "not W5's declared"),
                                         (dict(w5(), kind="other"), "not W5's declared"), (w5(adopted="official"), "not one of"),
                                         (w5(adopted="v9"), "not one of")])
def test_the_base_arm_refuses(verdict, why):
    with pytest.raises(SystemExit, match=why):
        X.base_arm(verdict)


def test_the_smoke_plan_reads_none_of_the_draws(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    for key, _ in (X.SMOKE_CACHE, X.SMOKE_SHARD):
        store.put(key, b"other bytes")
    with pytest.raises(SystemExit, match="SHA-256"):
        X.make_plan(store, smoke=True)
    assert "phase-a" in X.SMOKE_CACHE[0] and "w5-variants" not in X.SMOKE_CACHE[0] + X.SMOKE_SHARD[0] and X.SMOKE_DRAW not in X.DRAWS
    assert X.SMOKE_CACHE[1].startswith("d316d544") and X.SMOKE_SHARD[1].startswith("659b4f00")


def test_the_plan_takes_w5s_attempts_and_hashes(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    with pytest.raises(SystemExit, match="not stored"):
        X.make_plan(store)
    store.put(X.W5_VERDICT, json.dumps(w5(adopted="v2", attempts={str(k): 1 + (k == 12) for k in X.DRAWS})).encode())
    for k in X.DRAWS:
        a = 1 + (k == 12)
        store.put(X.V.cache_key(k, a), f"cache {k}".encode())
        store.put(X.V.report_key(k, a, "v2")[:-5] + "-shard0.json", f"shard {k}".encode())
    plan = X.make_plan(store)
    assert plan["base_arm"] == "v2" and plan["options"] == ["--core-margin", "0", "--core-squeeze-cap", "1.5"]
    assert plan["draws"]["12"]["attempt"] == 2 and plan["draws"]["12"]["cache_key"].endswith("draw12-cache/attempt2/index.json")
    assert plan["draws"]["9"]["cache_sha256"] == hashlib.sha256(b"cache 9").hexdigest()
    sh = X.plan_shell(plan)
    assert "BASE_ARM=v2\n" in sh and "BASE_OPTIONS='--core-margin 0 --core-squeeze-cap 1.5'" in sh and f"CACHE_SHA_32={plan['draws']['32']['cache_sha256']}" in sh
    store.put(X.W5_VERDICT, json.dumps(w5(attempts={})).encode())
    with pytest.raises(SystemExit, match="names no attempt"):
        X.make_plan(store)


# ---- the set ---------------------------------------------------------------------------------------------------------------------

def record(k, component="c01"):
    return dict(sign=f"s{k}", text=f"text {k}", signer_component=component, continuous=dict(state_key=f"k{k}", state_sha256=f"{k:064x}"))


def test_the_set_is_d20_minus_the_rater_draw_in_order():
    records = [record(k, ("c01", "c03", "c05")[k % 3]) for k in range(500)]
    rater = {f"s{k}" for k in range(0, 500, 2)} | {f"s{k}" for k in range(481, 500, 2)}      # 260 signs
    out = X.nonrater_payload(dict(set="D20", records=records), records, rater)
    assert out["set"] == "D20-nonrater" and out["sentences"] == 240 and [r["sign"] for r in out["records"]] == [f"s{k}" for k in range(1, 480, 2)]
    assert out["manifest_key"] == X.R10 and out["manifest_sha256"] == X.R10_SHA
    assert X.set_bytes(out) == X.set_bytes(json.loads(X.set_bytes(out)))           # deterministic bytes
    with pytest.raises(SystemExit, match="not D20"):
        X.nonrater_payload(dict(set="C20", records=records), records, rater)
    with pytest.raises(SystemExit, match="rater draw"):
        X.nonrater_payload(dict(set="D20", records=records), records, set(list(rater)[:259]))
    bad = list(records)
    bad[1] = record(1, "c00")
    with pytest.raises(SystemExit, match="signer group"):
        X.nonrater_payload(dict(set="D20", records=bad), bad, rater)


# ---- the control -----------------------------------------------------------------------------------------------------------------

def clip(sign, *, shift=0., speed=1.):
    lik = {f: [-2. + shift, -2.5, 7] for f in X.CONTROL_FORMS}
    return dict(sign=sign, entries=["A"], motion={X.FORM: dict(wrist_speed=speed)}, plans={"core_crossfade": dict(predicted=dict(frames=40))},
                likelihood=lik, hypotheses={X.FORM: "h"}, spotting={X.FORM: dict(own=dict(recall=.5))})


def test_the_control_reproduces_within_tolerance_and_counts_report_only_differences():
    stored = dict(clips=[clip(f"s{k}") for k in range(10)])
    mine = dict(clips=[clip(f"s{k}", shift=5e-4) for k in (3, 1, 7)])
    mine["clips"][0]["hypotheses"] = {X.FORM: "other"}
    out = X.control_rows(mine, stored)
    assert out["reproduced"] and out["clips"] == 3 and out["hypotheses_differ"] == 1 and out["largest_likelihood_gap"] == pytest.approx(5e-4)


@pytest.mark.parametrize("change,why", [
    (lambda c: c["motion"][X.FORM].update(wrist_speed=1.0000001), "motion"),
    (lambda c: c["plans"]["core_crossfade"]["predicted"].update(frames=41), "plan"),
    (lambda c: c["likelihood"]["real"].__setitem__(0, -2.0011), "real likelihood"),
    (lambda c: c["likelihood"][X.FORM].__setitem__(2, 8), "core_crossfade@predicted likelihood"),
    (lambda c: c["likelihood"].pop("blank@predicted"), "no blank@predicted"),
    (lambda c: c.update(sign="zz"), "not in W5"),
    (lambda c: c.update(entries=["B"]), "other words")])
def test_each_control_miss_voids(change, why):
    stored = dict(clips=[clip(f"s{k}") for k in range(4)])
    mine = dict(clips=[clip("s2")])
    change(mine["clips"][0])
    out = X.control_rows(mine, stored)
    assert not out["reproduced"] and any(why in m for m in out["misses"])


def test_a_control_miss_writes_a_void_marker_and_exits_3(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    stored = dict(clips=[clip("s1")])
    store.put("w5/shard.json", json.dumps(stored).encode())
    plan = dict(base_arm="official", smoke=False, draws={"9": dict(w5_shard_key="w5/shard.json", w5_shard_sha256=hashlib.sha256(json.dumps(stored).encode()).hexdigest(),
                                                                    cache_sha256="c" * 64)})
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    settings = dict(round20=dict(word_cache=dict(sha256="c" * 64, draw=9), finger_filter_report=[[5.0, 4], [1.9, 1]]))
    mine = dict(settings=settings, clips=[clip("s1", shift=.01)])
    (tmp_path / "mine.json").write_text(json.dumps(mine))
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    args = dict(store=f"dir:{tmp_path / 's'}", plan=str(tmp_path / "plan.json"), draw=9, shard=str(tmp_path / "mine.json"), void_prefix="D/void")
    assert X.run_control(types.SimpleNamespace(output_file=str(tmp_path / "c.json"), **args)) == 3
    assert store.exists(f"D/void/draw9-{DIGEST}.json") and json.loads((tmp_path / "c.json").read_text())["reproduced"] is False
    (tmp_path / "mine.json").write_text(json.dumps(dict(mine, clips=[clip("s1")])))
    assert X.run_control(types.SimpleNamespace(output_file=str(tmp_path / "c2.json"), **args)) == 0
    (tmp_path / "mine.json").write_text(json.dumps(dict(mine, clips=[clip("s1")], settings=dict(round20=dict(settings["round20"], finger_filter_report=[[1.9, 1]])))))
    assert X.run_control(types.SimpleNamespace(output_file=str(tmp_path / "c3.json"), **args)) == 3


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

SIGNS = [f"s{k}" for k in range(240)]


def draw_files(k, *, lik=None, spec=None, spot=None, speed=None, real=-3., arm="official", rng=None):
    """One draw's merged report, shard and control. ``lik`` / ``spec`` / ``spot`` / ``speed``: {arm: per-sentence effect} (default 0, 0, 0, ratio .5)."""
    rng = rng if rng is not None else np.random.default_rng(k)
    lik, spec, spot, speed = lik or {}, spec or {}, spot or {}, speed or {}
    clips = []
    for j, s in enumerate(SIGNS):
        own, mis = -2.5 + .1 * rng.normal(), -3.1 + .1 * rng.normal()
        likelihood = {X.FORM: [own, mis, 9], "real": [real, -3.5, 9], "blank": [-4., -4., 9], X.BLANK_PREDICTED: [-4., -4., 9]}
        spotting = {X.FORM: dict(own=dict(recall=.4))}
        speeds = {X.FORM: 4.}
        for name in X.FILTERS:
            f = X.fingers_form(name)
            d = lik.get(name, 0.) + .02 * rng.normal()
            dm = d - spec.get(name, 0.) + .02 * rng.normal()           # (own - mis) moves by d - dm = spec
            likelihood[f] = [own + d, mis + dm, 9]
            spotting[f] = dict(own=dict(recall=.4 + spot.get(name, 0.) + .02 * rng.normal()))
            speeds[f] = 4. * speed.get(name, .5) * (1 + .05 * rng.normal())
        clips.append(dict(sign=s, likelihood=likelihood, spotting=spotting, fingers={"core_crossfade": dict(dominant="Right", speed=speeds)}))
    margin, cap = X.V.ARMS[arm]
    settings = dict(core_margin=margin, timing="sign-fitted", recognizer_run="sign-recognizer-v2",
                    round20=dict(word_cache=dict(sha256=f"{k:064x}", draw=k, n=16), core_squeeze_cap=cap, finger_filter_report=[[5.0, 4], [1.9, 1]],
                                 sentences=dict(sha256=X.SET_SHA), predicted_duration=True))
    report = dict(settings=settings, signs=SIGNS, likelihood=dict(per_form=dict(real=[c["likelihood"]["real"][0] for c in clips],
                                                                                blank=[-4.] * 240)))
    shard = dict(settings=settings, clips=clips)
    control = dict(reproduced=True, smoke=False, base_arm=arm, missed=0, hypotheses_differ=0, largest_likelihood_gap=0., rule_sha256=DECLARED,
                   code_digest=X.code_digest())
    return report, shard, control


def all_draws(**kw):
    reports, shards, controls = {}, {}, {}
    for k in X.DRAWS:
        reports[k], shards[k], controls[k] = draw_files(k, **kw)
    return reports, shards, controls


def plan_for(arm="official"):
    return dict(base_arm=arm, w5_verdict=None, draws={str(k): dict(cache_sha256=f"{k:064x}") for k in X.DRAWS})


def decide(boot=400, arm="official", **kw):
    reports, shards, controls = all_draws(arm=arm, **kw)
    return X.verdict(plan_for(arm), reports, shards, controls, SIGNS, declared=DECLARED, boot=boot)


def test_both_arms_passing_adopt_e_the_smaller_change():
    out = decide()
    assert not out["void"] and out["passed"] == ["E", "W"] and out["adopted"] == "E"
    for name in ("E", "W"):
        assert all(out["arms"][name]["checks"].values())
        assert out["arms"][name]["finger_speed_ratio"]["ratio"] == pytest.approx(.5, abs=.01)
    assert out["rule"]["level_per_arm"] == .0125


@pytest.mark.parametrize("kw,arm,check", [
    (dict(lik={"E": -.05}), "E", "likelihood_over_blank"),
    (dict(spec={"E": -.05}), "E", "sentence_specific"),
    (dict(spot={"E": -.06}), "E", "spotting_guard"),
    (dict(speed={"E": .95}), "E", "finger_speed"),
    (dict(spec={"W": -.05}), "W", "sentence_specific")])
def test_each_condition_alone_blocks_its_arm(kw, arm, check):
    out = decide(**kw)
    other = "W" if arm == "E" else "E"
    assert out["arms"][arm]["checks"][check] is False and not out["arms"][arm]["passes"]
    assert sum(not v for v in out["arms"][arm]["checks"].values()) == 1
    assert out["arms"][other]["passes"] and out["adopted"] == other


def test_two_view_agreement_is_the_pinned_floor(monkeypatch):
    monkeypatch.setitem(X.TWO_VIEW, "W", (.02, .018, .03))       # its lower bound below raw's upper bound
    out = decide()
    assert out["arms"]["W"]["checks"]["two_view_agreement"] is False and out["passed"] == ["E"]


def test_none_passing_adopts_nothing():
    out = decide(lik={"E": -.05, "W": -.05})
    assert out["passed"] == [] and out["adopted"] is None and "no finger filter" in out["outcome"]


def test_the_guards_are_tested_at_the_bonferroni_level(monkeypatch):
    levels = []
    real = X.V.twoway_mean

    def spy(D, *, boot, level, seed=0):
        levels.append(level)
        return real(D, boot=boot, level=level, seed=seed)
    monkeypatch.setattr(X.V, "twoway_mean", spy)
    decide(boot=50)
    assert levels == [.0125, .0125, .025] * 2           # (b) and (c) at 0.025 / 2; spotting's 95% interval as W5's


def test_the_margins_bite_at_their_edge():
    m = dict(likelihood=np.full((24, 240), -.0149), specific=np.full((24, 240), -.0151), spotting=np.full((24, 240), -.0199),
             speed_filtered=np.full((24, 240), .85), speed_base=np.ones((24, 240)))
    out = X.arm_conditions(m, "E", boot=50)
    assert out["checks"]["likelihood_over_blank"] and not out["checks"]["sentence_specific"]
    m["speed_filtered"][:] = .849
    out = X.arm_conditions(m, "E", boot=50)
    assert out["checks"]["spotting_guard"] and out["checks"]["finger_speed"]
    m["spotting"][:] = -.0201
    m["speed_filtered"][:] = .8501
    out = X.arm_conditions(m, "E", boot=50)
    assert not out["checks"]["spotting_guard"] and not out["checks"]["finger_speed"]


def test_twoway_ratio_is_the_mean_of_per_draw_ratios():
    A = np.vstack([np.tile([1., 2.], 25), np.full(50, 2.)])
    A[0, 7] = np.nan                                                  # a sentence without a speed: left out of its draw's sums
    B = np.vstack([np.full(50, 2.), np.full(50, 4.)])
    out = X.twoway_ratio(A, B, boot=300)
    first = np.nansum(A[0]) / B[0][np.isfinite(A[0])].sum()
    assert out["per_draw"] == [round(first, 6), .5] and out["ratio"] == pytest.approx((first + .5) / 2, abs=1e-6)
    assert .5 - 1e-9 <= out["ci95"][0] < out["ratio"] < out["ci95"][1] <= 1. + 1e-9      # no resample leaves the range its sentences span


@pytest.mark.parametrize("passed,adopted", [(["E", "W"], "E"), (["W", "E"], "E"), (["W"], "W"), (["E"], "E"), ([], None)])
def test_adoption_prefers_e(passed, adopted):
    assert X.adopt(passed) == adopted


@pytest.mark.parametrize("change,why", [
    (lambda r, s, c: c.update(reproduced=False), "did not reproduce"),
    (lambda r, s, c: c.update(smoke=True), "smoke"),
    (lambda r, s, c: c.update(base_arm="v1"), "another arm"),
    (lambda r, s, c: r["settings"].update(core_margin=0.), "options"),
    (lambda r, s, c: r["settings"]["round20"].update(finger_filter_report=[[1.9, 1]]), "finger filters"),
    (lambda r, s, c: r["settings"]["round20"]["word_cache"].update(n=4), "cache"),
    (lambda r, s, c: r["settings"]["round20"]["word_cache"].update(draw=8), "cache"),
    (lambda r, s, c: r["settings"]["round20"].update(sentences=dict(sha256="0" * 64)), "non-rater set"),
    (lambda r, s, c: r["settings"].update(recognizer_run="sign-recognizer-v3d"), "recogniser"),
    (lambda r, s, c: r["likelihood"]["per_form"]["real"].__setitem__(0, -2.9), "another environment"),
    (lambda r, s, c: s.update(settings=dict(s["settings"], seed=1)), "not its report's")])
def test_void_reasons(change, why):
    reports, shards, controls = all_draws()
    r, s, c = reports[17], shards[17], controls[17]
    r["settings"] = json.loads(json.dumps(r["settings"]))
    s["settings"] = json.loads(json.dumps(s["settings"])) if why == "not its report's" else r["settings"]
    change(r, s, c)
    out = X.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)
    assert out["void"] and out["adopted"] is None and any(why in v for v in out["void_reasons"]), out["void_reasons"]


def test_the_verdict_refuses_missing_draws_or_other_clips():
    reports, shards, controls = all_draws()
    del controls[30]
    with pytest.raises(SystemExit, match="not final"):
        X.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)
    reports, shards, controls = all_draws()
    shards[9]["clips"] = shards[9]["clips"][:-1]
    with pytest.raises(SystemExit, match="other clips"):
        X.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)


def test_a_control_miss_is_a_void_verdict_whatever_draws_are_missing():
    reports, shards, controls = all_draws()
    controls[10]["reproduced"] = False
    for k in range(11, 33):                                          # the pods stopped after the void draw
        del reports[k], shards[k], controls[k]
    out = X.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)
    assert out["void"] and out["adopted"] is None and out["draws_read"] == [9, 10] and out["missing_draws"] == list(range(11, 33))
    assert "not retried" in out["outcome"] and any("did not reproduce" in v for v in out["void_reasons"])


def test_the_verdict_refuses_another_rule_or_other_code():
    for change, why in ((lambda c: c[13].update(rule_sha256="b" * 64), "names rule"),
                        (lambda c: c[13].update(code_digest="c" * 64), "read by code"),
                        (lambda c: [c[k].update(code_digest="c" * 64) for k in c], "not this code")):
        reports, shards, controls = all_draws()
        change(controls)
        with pytest.raises(SystemExit, match=why):
            X.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)


def test_a_declared_verdict_reads_the_rules_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "check_declared", lambda sha: sha)
    args = dict(store=f"dir:{tmp_path / 's'}", prefix="D", declared_sha=DECLARED, output_file=str(tmp_path / "v.json"))
    with pytest.raises(SystemExit, match="bootstrap"):
        X.run_verdict(types.SimpleNamespace(bootstrap=2000, **args))
    with pytest.raises(SystemExit, match="not stored"):                  # past the bootstrap check: W5's verdict is the next stop
        X.run_verdict(types.SimpleNamespace(bootstrap=X.BOOT, **args))


def test_the_verdict_records_w5s_stored_time_and_the_declaration(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path / "s")
    store.put(X.W5_VERDICT, json.dumps(w5(attempts={str(k): 1 for k in X.DRAWS})).encode())
    for k in X.DRAWS:
        store.put(X.V.cache_key(k, 1), b"c")
        store.put(X.V.report_key(k, 1, "official")[:-5] + "-shard0.json", b"s")
    plan = X.make_plan(store)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", plan["w5_verdict"]["last_modified"])
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n\n**Declared 2026-12-21 22:10 UTC** by the coordinator.\n")
    assert X.declared_time(rule) == "2026-12-21 22:10 UTC"
    committed = X.declared_time(X.RULE)                          # None before the declaration, its stamp after
    head = X.RULE.read_text()[:4000]
    assert (committed is None and "not yet declared" in head) or (
        committed is not None and re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", committed) and "not yet declared" not in head.lower())
    out = decide(boot=50)
    assert "declared_utc" in out["rule"] and out["rule"]["declared_sha256"] == DECLARED


def test_the_base_arms_options_are_checked_against_the_plans_arm():
    out = decide(arm="v2")
    assert not out["void"] and out["base_arm"] == "v2"
    reports, shards, controls = all_draws(arm="v2")
    out = X.verdict(plan_for("official"), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)
    assert out["void"]


# ---- mutants of the decision code: each must break the battery --------------------------------------------------------------

MUTANTS = [
    ('PREFERENCE = ("E", "W")', 'PREFERENCE = ("W", "E")'),
    ("level = ALPHA / len(FILTERS)", "level = ALPHA"),
    ('lik["lower_adjusted"] > -LIKELIHOOD_MARGIN', 'lik["difference"] > -LIKELIHOOD_MARGIN'),
    ('spec["lower_adjusted"] > -SPECIFIC_MARGIN', 'True'),
    ('spot["ci95"][0] > SPOT_FLOOR', 'spot["ci95"][1] > SPOT_FLOOR'),
    ('speed["ci95"][1] <= SPEED_RATIO_CAP', 'speed["ratio"] <= SPEED_RATIO_CAP'),
    ("mine[1] > raw[2]", "mine[0] > raw[0]"),
    ("spec.append(np.nan if a is None or b is None else (a[0] - a[1]) - (b[0] - b[1]))", "spec.append(np.nan if a is None or b is None else a[0] - b[0])"),
    ("lik.append(np.nan if a is None or b is None else a[0] - b[0])", "lik.append(np.nan if a is None or b is None else a[1] - b[1])"),
    ('if c.get("reproduced") is not True:', 'if False:'),
    ("if not gap <= LIKELIHOOD_TOLERANCE or a[2] != b[2]:", "if not gap <= 10 * LIKELIHOOD_TOLERANCE or a[2] != b[2]:"),
    ('if c["motion"].get(FORM) != s["motion"].get(FORM):', 'if False:'),
    ('    if w5.get("void"):\n        return "official"', '    if w5.get("void"):\n        return w5.get("adopted") or "official"'),
    ("passed = [n for n in PREFERENCE if arms[n][\"passes\"]]", "passed = [n for n in PREFERENCE if arms[n][\"checks\"][\"likelihood_over_blank\"]]"),
    # the provenance refusals (review of 4b38eaf, item 1): each removed, and each != flipped
    ('    if other_rule:\n        raise SystemExit', '    if False:\n        raise SystemExit'),
    ('if controls[k].get("rule_sha256") != declared]', 'if controls[k].get("rule_sha256") == declared]'),
    ("    if present and digests != {code_digest()}:", "    if False:"),
    ("    if present and digests != {code_digest()}:", "    if present and digests == {code_digest()}:"),
    ("    if args.bootstrap != BOOT:", "    if False:"),
    ("    if args.bootstrap != BOOT:", "    if args.bootstrap == BOOT:"),
]


def battery(mod) -> bool:
    """The decision expectations, on a module built from (possibly mutated) source; True when every one holds."""
    try:
        global X
        saved, X = X, mod
        try:
            out = decide(boot=200)
            assert out["adopted"] == "E" and out["rule"]["level_per_arm"] == .0125
            for kw, arm, check in [(dict(lik={"E": -.05}), "E", "likelihood_over_blank"), (dict(spec={"E": -.05}), "E", "sentence_specific"),
                                   (dict(spot={"E": -.06}), "E", "spotting_guard"), (dict(speed={"E": .95}), "E", "finger_speed")]:
                o = decide(boot=200, **kw)
                assert o["arms"][arm]["checks"][check] is False and o["adopted"] == "W"
            m = dict(likelihood=np.full((24, 240), -.0149), specific=np.full((24, 240), -.0151), spotting=np.full((24, 240), -.0201),
                     speed_filtered=np.full((24, 240), .86), speed_base=np.ones((24, 240)))
            c = mod.arm_conditions(m, "E", boot=50)["checks"]
            assert c["likelihood_over_blank"] and not c["sentence_specific"] and not c["spotting_guard"] and not c["finger_speed"]
            with pytest.MonkeyPatch.context() as mp:
                mp.setitem(mod.TWO_VIEW, "W", (.02, .018, .03))
                assert decide(boot=100)["passed"] == ["E"]
            o = decide(boot=200, lik={"E": -.05}, spec={"E": -.05})       # the deranged reference moves with the own one
            assert o["arms"]["E"]["checks"]["likelihood_over_blank"] is False and o["arms"]["E"]["checks"]["sentence_specific"] is False
            # bounds, not point estimates: draws alternate, so each mean is inside its margin and each bound outside
            alt = np.where(np.arange(24)[:, None] % 2 == 0, 1., 0.) * np.ones((24, 240))
            m3 = dict(likelihood=-.03 * alt + .004 * (1 - alt), specific=np.zeros((24, 240)), spotting=-.06 * alt + .03 * (1 - alt),
                      speed_filtered=.70 * alt + .98 * (1 - alt), speed_base=np.ones((24, 240)))
            c3 = mod.arm_conditions(m3, "E", boot=400)
            assert not c3["checks"]["likelihood_over_blank"] and not c3["checks"]["spotting_guard"] and not c3["checks"]["finger_speed"]
            assert c3["likelihood_over_blank"]["difference"] > -.015 and c3["finger_speed_ratio"]["ratio"] < .85 and c3["spotting"]["ci95"][1] > -.02
            m2 = dict(likelihood=np.zeros((24, 240)), specific=np.zeros((24, 240)), spotting=np.zeros((24, 240)),
                      speed_filtered=np.full((24, 240), .5), speed_base=np.ones((24, 240)))
            with pytest.MonkeyPatch.context() as mp:
                lv = []
                real = mod.V.twoway_mean
                mp.setattr(mod.V, "twoway_mean", lambda D, *, boot, level, seed=0: (lv.append(level), real(D, boot=boot, level=level, seed=seed))[1])
                mod.arm_conditions(m2, "E", boot=50)
                assert lv[:2] == [.0125, .0125]
            reports, shards, controls = all_draws()
            controls[20]["reproduced"] = False
            assert mod.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50)["void"]
            for change in (lambda c: c[13].update(rule_sha256="b" * 64), lambda c: c[13].update(code_digest="c" * 64)):
                reports, shards, controls = all_draws()
                change(controls)
                assert refuses(lambda: mod.verdict(plan_for(), reports, shards, controls, SIGNS, declared=DECLARED, boot=50))
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(mod, "check_declared", lambda sha: sha)
                ns = dict(store="dir:/nonexistent-w2b", prefix="D", declared_sha=DECLARED, output_file="/nonexistent-w2b/v.json")
                assert refuses(lambda: mod.run_verdict(types.SimpleNamespace(bootstrap=2000, **ns)), "bootstrap")
                assert refuses(lambda: mod.run_verdict(types.SimpleNamespace(bootstrap=mod.BOOT, **ns)), "not stored")
            stored = dict(clips=[clip("s1")])
            assert not mod.control_rows(dict(clips=[clip("s1", shift=2e-3)]), stored)["reproduced"]
            assert not mod.control_rows(dict(clips=[clip("s1", speed=2.)]), stored)["reproduced"]
            assert mod.base_arm(dict(w5(adopted="v2"), void=True)) == "official"
            return True
        finally:
            X = saved
    except (AssertionError, SystemExit):
        return False


def refuses(fn, match: str = "") -> bool:
    """True when ``fn`` stops with a SystemExit whose message holds ``match``."""
    try:
        fn()
    except SystemExit as error:
        return match in str(error)
    return False


def module_from(source: str):
    mod = types.ModuleType("w2b_mutant")
    mod.__file__ = str(ROOT / "scripts/w2b_finger_read.py")
    exec(compile(source, "w2b_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))


# ---- first read stands, start markers --------------------------------------------------------------------------------------------

def store_at(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    return DirectoryStore(tmp_path / "s")


def marker(store, run, digest=DIGEST, place=PLACE):
    store.put(f"D/started/v1-{digest}-{run}.json", json.dumps(dict(code_digest=digest, environment=place, run=run)).encode())


def test_preflight_refuses_any_key_outside_the_kept_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    store = store_at(tmp_path)
    for key in ("D/smoke/1/x.json", "D/inputs/d20-nonrater.json", "D/draws/draw9/control.json", "D/logs/smoke-x.log"):
        store.put(key, json.dumps(dict(code_digest=DIGEST, environment=PLACE)).encode())
    assert X.check_rerun(store, "D", 0, DIGEST, PLACE, None, tmp_path / "o") == [k for k in X.PODS[0] if k != 9]
    for stray in ("D/verdict.json", "D/draw9/x.json"):
        store.put(stray, b"{}")
        with pytest.raises(SystemExit, match="stands outside"):
            X.check_rerun(store, "D", 0, DIGEST, PLACE, "a cause", tmp_path / "o")
        (tmp_path / "s" / stray).unlink()


def test_a_running_pod_blocks_only_itself_and_abandoning_needs_the_pod_id(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    store = store_at(tmp_path)
    marker(store, "20261222T050000Zp0")
    X.check_rerun(store, "D", 1, DIGEST, PLACE, None, tmp_path / "o1")                 # pod 1 is not blocked by pod 0
    with pytest.raises(SystemExit, match="may still be running"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "cause", tmp_path / "o0")
    with pytest.raises(SystemExit, match="pod <id>"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "it died", tmp_path / "o0", ("20261222T050000Zp0",))
    with pytest.raises(SystemExit, match="rerun needs --rerun-cause"):
        store.put("D/logs/20261222T050000Zp0.log", b"x")
        X.check_rerun(store, "D", 0, DIGEST, PLACE, None, tmp_path / "o0")
    todo = X.check_rerun(store, "D", 0, DIGEST, PLACE, "pod abcdefgh12 gone; the run stopped", tmp_path / "o0")
    assert todo == list(X.PODS[0]) and json.loads((tmp_path / "o0" / "rerun.json").read_text())["earlier"]


def test_a_seen_draw_is_never_read_again(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    store = store_at(tmp_path)
    store.put("D/partial/20261222T050000Zp0/draw11/run-20261222T050000Zp0-shard0.json", b"{}")
    with pytest.raises(SystemExit, match="draw 11 was read .*recover-draw"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "cause", tmp_path / "o")
    store.put("D/draws/draw11/control.json", json.dumps(dict(code_digest=DIGEST, environment=PLACE)).encode())      # recovered: final
    assert 11 not in X.check_rerun(store, "D", 0, DIGEST, PLACE, "cause", tmp_path / "o2")
    store.put("D/partial/20261222T050000Zp1/draw25/plan.json", b"{}")                    # no shard: not seen
    assert 25 in X.check_rerun(store, "D", 1, DIGEST, PLACE, None, tmp_path / "o3")


def test_a_void_of_this_code_or_another_place_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    store = store_at(tmp_path)
    store.put(f"D/void/draw10-{DIGEST}.json", b"{}")
    with pytest.raises(SystemExit, match="voided"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "cause", tmp_path / "o")
    X.check_rerun(store, "D", 1, DIGEST, PLACE, "cause", tmp_path / "o1")              # another pod's draws: only a cause
    store = store_at(tmp_path / "b")
    marker(store, "20261222T050000Zp0", place=dict(PLACE, gpu="NVIDIA A40"))
    store.put("D/logs/20261222T050000Zp0.log", b"x")
    store.put("D/draws/draw9/control.json", json.dumps(dict(code_digest=DIGEST, environment=PLACE)).encode())
    with pytest.raises(SystemExit, match="same environment"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "cause", tmp_path / "o2")


def test_the_start_marker_is_write_once_per_pod(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "rule_sha256", lambda: "r" * 64)
    monkeypatch.setattr(X.P, "environment", lambda: PLACE)
    store = store_at(tmp_path)
    args = dict(store=f"dir:{tmp_path / 's'}", prefix="D", out_dir=str(tmp_path / "o"))
    assert X.run_start(types.SimpleNamespace(run="20261222T050000Zp0", **args)) == 0
    assert X.run_start(types.SimpleNamespace(run="20261222T050000Zp1", **args)) == 0
    with pytest.raises(SystemExit, match="another start"):
        X.run_start(types.SimpleNamespace(run="20261222T060000Zp0", **args))
    with pytest.raises(SystemExit, match="<UTC>p<pod>"):
        X.run_start(types.SimpleNamespace(run="20261222T060000Z", **args))
    assert len(store.list("D/started/")) == 2


def test_uploads_go_control_last_and_refuse_any_stored_key(tmp_path):
    d = tmp_path / "draw9"
    d.mkdir()
    for name in ("control.json", "run-Rp0.json", "run-Rp0-shard0.json", "recovered-from.json"):
        (d / name).write_text("{}")
    keys = [k for _, k in X.ordered_uploads(d, "D/draws/draw9")]
    assert keys == [f"D/draws/draw9/{n}" for n in ("recovered-from.json", "run-Rp0-shard0.json", "run-Rp0.json", "control.json")]
    v = tmp_path / "v"
    v.mkdir()
    (v / "verdict.json").write_text("{}")
    (v / "notes.json").write_text("{}")
    assert [k for _, k in X.ordered_uploads(v, "D")][-1] == "D/verdict.json"
    store = store_at(tmp_path)
    store.put("D/draws/draw9/run-Rp0.json", b"{}")
    with pytest.raises(SystemExit, match="write-once"):
        X.run_upload(types.SimpleNamespace(store=f"dir:{tmp_path / 's'}", out_dir=str(d), prefix="D/draws/draw9", partial=False))
    assert X.run_upload(types.SimpleNamespace(store=f"dir:{tmp_path / 's'}", out_dir=str(d), prefix="D/draws/draw9", partial=True)) == 0


def test_the_script_never_names_c20_the_reserve_or_test():
    low = SOURCE.lower()
    for word in ("c20.json", "reserve", "test_rgb", "/test/"):
        assert word not in low


# ---- the job, with stand-ins ------------------------------------------------------------------------------------------------------

STUB = r"""#!/bin/bash
echo "$*" >> "$STUB_LOG"
arg() { local want=$1 prev="" a; shift; for a in "$@"; do [ "$prev" = "$want" ] && { echo "$a"; return; }; prev=$a; done; }
case "$*" in
  *round15_compose_eval.py*) echo "BLEU 9.999 likelihood -1.234"; [ "${FAIL_RUN:-0}" = 1 ] && exit 1
     out=$(arg --output-file "$@"); [ -n "$out" ] && { mkdir -p "$(dirname "$out")"; echo '{}' > "$out"; }; exit 0 ;;
esac
if [[ "$*" == *" inputs "* && "${FAIL_INPUTS:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *" plan "* ]]; then
  [[ "$*" != *"--smoke"* && "${NO_W5:-0}" = 1 ]] && exit 1
  sh=$(arg --sh-file "$@"); out=$(arg --output-file "$@"); mkdir -p "$(dirname "$out")"; echo '{}' > "$out"
  { echo "BASE_ARM=official"; echo "BASE_OPTIONS='--core-margin 0.1'"; for k in 0 $(seq 9 32); do echo "CACHE_KEY_$k=c/$k"; echo "CACHE_SHA_$k=s$k"; done; } > "$sh"; exit 0
fi
if [[ "$*" == *" preflight "* ]]; then [ "${FAIL_PREFLIGHT:-0}" = 1 ] && exit 1; echo "${STUB_TODO:-9 10}" > "$(arg --todo-file "$@")"; exit 0; fi
if [[ "$*" == *" others "* && "${OTHERS_FAIL:-0}" = 1 ]]; then exit 1; fi
if [[ "$*" == *" recover-draw "* && "${RECOVER_VOID:-0}" = 1 ]]; then exit 3; fi
if [[ "$*" == *" control "* ]]; then
  out=$(arg --output-file "$@"); echo '{}' > "$out"
  [[ "$*" == *"--draw 10"* && "${VOID_10:-0}" = 1 ]] && exit 3; exit 0
fi
if [[ "$*" == *" verdict "* ]]; then out=$(arg --output-file "$@"); mkdir -p "$(dirname "$out")"; echo '{}' > "$out"; exit "${VERDICT_EXIT:-0}"; fi
exit 0
"""


def run_job(tmp_path, **env):
    import os
    import stat
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    df = "#!/bin/bash\necho 'Filesystem 1024-blocks Used Available Capacity Mounted'\necho 'x 1 1 104857600 1% /'\n"
    for name, text in (("python", STUB), ("uv", "#!/bin/bash\nexit 0\n"), ("timeout", "#!/bin/bash\nshift 3\nexec \"$@\"\n"), ("df", df)):
        path = bin_dir / name
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.log"
    log.write_text("")
    base = dict(PATH=f"{bin_dir}:{os.environ['PATH']}", VENV_BIN=str(bin_dir), ST_REPO=str(ROOT), WORK=str(tmp_path / "w"), R2ENV=str(tmp_path / "none"),
                STUB_LOG=str(log), MIN_FREE_GB="0", HOME=str(tmp_path))
    before = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    done = subprocess.run(["bash", str(JOB)], env=dict(base, **env), capture_output=True, text=True, timeout=120)
    assert subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout == before   # the stand-ins write nothing in the repository
    return done.returncode, log.read_text().splitlines(), done.stdout


def sub(calls, name):
    return [c for c in calls if c.split()[1:2] == [name]]


def test_the_job_script_guards():
    text = JOB.read_text()
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    assert 'EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}' in text and "run inputs --expect-gpu" in text and 'GPU_STRICT=1 GPU="NVIDIA L40S"' in text
    smoke_end, full = text.index('if [ "${SMOKE:-0}" = 1 ]'), text.index("W2B_DECLARED is not set: no declared read")
    assert smoke_end < full < text.index("run preflight --declared-sha") < text.index("run start --prefix") < text.index('for k in $TODO')
    assert full < text.index("run preflight --declared-sha") < text.index("recover-draw --declared-sha") < text.index("run start --prefix")
    assert text.index("run others --prefix") < text.index('read_draw "$k"') and "mark-failed" not in text and "failed/" not in text
    for limit in ("RUN_TIMEOUT", "MERGE_TIMEOUT", "CONTROL_TIMEOUT", "UPLOAD_TIMEOUT", "VERDICT_TIMEOUT", "STEP_TIMEOUT", "BUDGET_SECONDS"):
        assert f"{limit}=${{{limit}:-" in text, limit
    assert "timeout -k 60" in text and "df -Pk" in text and '> "$W/quiet/$name.log" 2>&1' in text


def test_job_smoke_only(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="0", SMOKE="1")
    assert status == 0 and "W2B-FINGER-READ-DONE 0" in out and "SMOKE done" in out
    assert not sub(calls, "preflight") and not sub(calls, "start")
    runs = [c for c in calls if "round15_compose_eval.py run" in c]
    assert len(runs) == 1 and "--clips 5" in runs[0] and "--word-cache-key c/0" in runs[0] and "--core-margin 0.1" in runs[0]
    assert "--draw 0" in sub(calls, "control")[0] and "--void-prefix" not in sub(calls, "control")[0]
    assert any("/smoke/" in c for c in sub(calls, "upload")) and "9.999" not in out


def test_job_refuses_a_declared_read_without_the_rule(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="1")
    assert status == 1 and "W2B_DECLARED is not set" in out and not sub(calls, "preflight")


def test_job_reads_its_todo_draws_in_order_and_prints_no_figure(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="0", W2B_DECLARED="x", STUB_TODO="9 10 11")
    assert status == 0, out
    runs = [c for c in calls if "round15_compose_eval.py run" in c and "--clips 240" in c]
    assert [re.search(r"--word-cache-key (\S+)", c).group(1) for c in runs] == ["c/9", "c/10", "c/11"]
    assert all("--finger-filter-report 5,4 --finger-filter-report 1.9,1" in c and "--sentences-sha256 " + X.SET_SHA in c for c in runs)
    order = [c.split()[1] for c in calls if c.split()[1] in ("plan", "preflight", "start", "others", "control", "upload")]
    assert order[:3] == ["plan", "control", "upload"]                          # the smoke first
    declared = order[3:]
    assert declared[:3] == ["plan", "preflight", "start"] and declared[3:] == ["others", "control", "upload"] * 3
    finals = [c.split("--prefix ")[1].split()[0] for c in sub(calls, "upload") if "/draws/" in c]
    assert [f.rsplit("/", 1)[1] for f in finals] == ["draw9", "draw10", "draw11"]
    assert "9.999" not in out and "-1.234" not in out


def test_job_promotes_a_void_draw_and_stops(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="0", W2B_DECLARED="x", STUB_TODO="9 10 11", VOID_10="1")
    assert status == 3 and "W2B-FINGER-READ-DONE 3" in out and "do not retry" in out
    ups = [c.split("--prefix ")[1].split()[0] for c in sub(calls, "upload")]
    assert [u.rsplit("/", 1)[1] for u in ups if "/draws/" in u] == ["draw9", "draw10"]    # the void draw is promoted for the void verdict
    assert not any("draw11" in u for u in ups) and not [c for c in calls if "--word-cache-key c/11" in c]
    assert not sub(calls, "mark-failed")


def test_job_stops_when_the_read_is_void(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="1", W2B_DECLARED="x", STUB_TODO="21 22", OTHERS_FAIL="1")
    assert status == 1 and "this pod stops" in out and not [c for c in calls if "--clips 240" in c]


def test_job_stops_without_w5s_verdict_or_a_preflight(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="0", W2B_DECLARED="x", NO_W5="1")
    assert status == 1 and "plan refused" in out and not sub(calls, "preflight")
    status, calls, _ = run_job(tmp_path / "b", W2B_PHASE="draws", W2B_POD="0", W2B_DECLARED="x", FAIL_PREFLIGHT="1")
    assert status == 1 and not sub(calls, "start") and not [c for c in calls if "--clips 240" in c]


def test_job_recovers_only_after_the_declared_preflight(tmp_path):
    status, calls, _ = run_job(tmp_path, W2B_PHASE="draws", W2B_POD="0", W2B_DECLARED="x", RECOVER_DRAWS="partial/20261222T050000Zp0/draw12 draws/draw13")
    assert status == 0
    names = [c.split()[1] for c in calls]
    assert names.index("preflight") < names.index("recover-draw") < names.index("start")
    assert "--recover partial/20261222T050000Zp0/draw12 draws/draw13" in sub(calls, "preflight")[0]
    rec = sub(calls, "recover-draw")
    assert [re.search(r"--draw (\d+)", c).group(1) for c in rec] == ["12", "13"] and all("--declared-sha x" in c and "preflight.json" in c for c in rec)
    status, calls, out = run_job(tmp_path / "v", W2B_PHASE="draws", W2B_POD="0", W2B_DECLARED="x", RECOVER_DRAWS="draws/draw13", RECOVER_VOID="1")
    assert status == 3 and "not retried" in out and not sub(calls, "start")


def test_job_verdict_phase(tmp_path):
    status, calls, out = run_job(tmp_path, W2B_PHASE="verdict", W2B_DECLARED="x")
    assert status == 0 and sub(calls, "verdict") and sub(calls, "upload")[-1].split("--prefix ")[1].split()[0].endswith("w2b-fingers")
    status, _, out = run_job(tmp_path / "v", W2B_PHASE="verdict", W2B_DECLARED="x", VERDICT_EXIT="2")
    assert status == 3 and "void" in out
    status, _, out = run_job(tmp_path / "n", W2B_PHASE="verdict")
    assert status == 1 and "W2B_DECLARED is not set" in out
    status, _, out = run_job(tmp_path / "p", W2B_PHASE="draws", W2B_POD="2")
    assert status == 1 and "W2B_POD must be 0 or 1" in out


# ---- review of 4b38eaf: cut uploads, recovery after the declared preflight, the other pod --------------------------------------

RUN0 = "20261222T050000Zp0"


def recover_setup(tmp_path, monkeypatch):
    """A store with W5's stored shard of draw 11 and a plan; the draw's own files (shard, report, control) as a run left them."""
    from signtranslator.data.text_motion_dataset import DirectoryStore
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "rule_sha256", lambda: DECLARED)
    monkeypatch.setattr(X, "check_declared", lambda sha: sha)
    monkeypatch.setattr(X.P, "environment", lambda: PLACE)
    store = DirectoryStore(tmp_path / "s")
    stored = json.dumps(dict(clips=[clip("s1"), clip("s2")])).encode()
    store.put("w5/draw11-shard0.json", stored)
    plan = dict(base_arm="official", smoke=False, draws={"11": dict(w5_shard_key="w5/draw11-shard0.json", w5_shard_sha256=hashlib.sha256(stored).hexdigest(),
                                                                     cache_sha256="c" * 64)})
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    settings = dict(round20=dict(word_cache=dict(sha256="c" * 64, draw=11), finger_filter_report=[[5.0, 4], [1.9, 1]]))
    files = {f"run-{RUN0}-shard0.json": json.dumps(dict(settings=settings, clips=[clip("s1"), clip("s2")])).encode(),
             f"run-{RUN0}.json": json.dumps(dict(settings=settings, report=True)).encode()}
    return store, files


def preflight(tmp_path, store, recover, out="o"):
    todo = X.check_rerun(store, "D", 0, DIGEST, PLACE, "pod abcdefgh12 gone; cut upload", tmp_path / out, (), tuple(recover))
    P = tmp_path / out / "preflight.json"
    P.write_text(json.dumps(dict(declared_rule_sha256=DECLARED, recover=list(recover), todo=todo)))
    return todo, P


def recover(tmp_path, source, pre, out="r"):
    return X.run_recover_draw(types.SimpleNamespace(store=f"dir:{tmp_path / 's'}", prefix="D", source=source, draw=11, plan=str(tmp_path / "plan.json"),
                                                    out_dir=str(tmp_path / out), void_prefix="D/void", declared_sha=DECLARED, preflight_file=str(pre)))


@pytest.mark.parametrize("cut", [1, 2])
@pytest.mark.parametrize("copy", [None, "no-control", "with-control"])
def test_a_cut_draw_upload_is_seen_and_recovered_to_final(tmp_path, monkeypatch, cut, copy):
    store, files = recover_setup(tmp_path, monkeypatch)
    order = [f"run-{RUN0}-shard0.json", f"run-{RUN0}.json"]                  # the draw's upload order, control.json after them
    for name in order[:cut]:
        store.put(f"D/draws/draw11/{name}", files[name])
    control = None
    if copy:
        for name in order:
            store.put(f"D/partial/{RUN0}/draw11/{name}", files[name])
        if copy == "with-control":
            control = json.dumps(dict(reproduced=True, rule_sha256=DECLARED, code_digest=DIGEST, environment=PLACE, first=True)).encode()
            store.put(f"D/partial/{RUN0}/draw11/control.json", control)
    if cut == 1 and copy is None:                                              # no report anywhere: merged on recovery
        monkeypatch.setattr(X, "merge_quietly", lambda shard, output, log, st: Path(output).write_bytes(files[order[1]]))
    with pytest.raises(SystemExit, match="draw 11 was read"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "cause", tmp_path / "o0")       # seen: never read again unless named
    source = f"partial/{RUN0}/draw11" if copy else "draws/draw11"
    todo, pre = preflight(tmp_path, store, [source])
    assert 11 not in todo
    assert recover(tmp_path, source, pre) == 0
    assert store.exists("D/draws/draw11/control.json") and store.exists("D/draws/draw11/recovered-from.json")
    for name in order:
        assert store.get(f"D/draws/draw11/{name}") == files[name]
    if control is not None:
        assert store.get("D/draws/draw11/control.json") == control            # the first control stands
    else:
        assert json.loads(store.get("D/draws/draw11/control.json"))["reproduced"] is True
    assert X.draw_state(store, "D/")[11]["final"]


def test_nothing_stored_is_not_seen_and_a_differing_copy_refuses(tmp_path, monkeypatch):
    store, files = recover_setup(tmp_path, monkeypatch)
    todo, _ = preflight(tmp_path, store, [], out="o1")
    assert 11 in todo                                                          # cut before the first key: nothing was seen
    name = f"run-{RUN0}-shard0.json"
    store.put(f"D/draws/draw11/{name}", files[name])
    store.put(f"D/partial/{RUN0}/draw11/{name}", files[name] + b" ")
    source = f"partial/{RUN0}/draw11"
    _, pre = preflight(tmp_path, store, [source], out="o2")
    with pytest.raises(SystemExit, match="other bytes"):
        recover(tmp_path, source, pre)


def test_recovery_runs_only_after_the_declared_preflight_that_names_it(tmp_path, monkeypatch):
    store, files = recover_setup(tmp_path, monkeypatch)
    for name, data in files.items():
        store.put(f"D/draws/draw11/{name}", data)
    with pytest.raises(SystemExit, match="only after the declared preflight"):
        recover(tmp_path, "draws/draw11", tmp_path / "none.json")
    (tmp_path / "p.json").write_text(json.dumps(dict(declared_rule_sha256="b" * 64, recover=["draws/draw11"])))
    with pytest.raises(SystemExit, match="did not clear"):
        recover(tmp_path, "draws/draw11", tmp_path / "p.json")
    (tmp_path / "p.json").write_text(json.dumps(dict(declared_rule_sha256=DECLARED, recover=[])))
    with pytest.raises(SystemExit, match="did not clear"):
        recover(tmp_path, "draws/draw11", tmp_path / "p.json")
    with pytest.raises(SystemExit, match="not a seen"):
        preflight(tmp_path, store, ["draws/draw12"], out="o3")


def test_a_recovered_control_miss_is_promoted_and_returns_3(tmp_path, monkeypatch):
    store, files = recover_setup(tmp_path, monkeypatch)
    bad = json.loads(files[f"run-{RUN0}-shard0.json"])
    bad["clips"][0]["likelihood"]["real"][0] += .01
    store.put(f"D/draws/draw11/run-{RUN0}-shard0.json", json.dumps(bad).encode())
    store.put(f"D/draws/draw11/run-{RUN0}.json", files[f"run-{RUN0}.json"])
    _, pre = preflight(tmp_path, store, ["draws/draw11"])
    assert recover(tmp_path, "draws/draw11", pre) == 3
    assert json.loads(store.get("D/draws/draw11/control.json"))["reproduced"] is False and store.exists(f"D/void/draw11-{DIGEST}.json")


def test_a_resumed_upload_skips_identical_keys_and_refuses_others(tmp_path):
    store = store_at(tmp_path)
    d = tmp_path / "draw9"
    d.mkdir()
    for name in ("run-Rp0-shard0.json", "run-Rp0.json", "control.json"):
        (d / name).write_text(name)
    store.put("D/draws/draw9/run-Rp0-shard0.json", b"run-Rp0-shard0.json")
    args = dict(store=f"dir:{tmp_path / 's'}", out_dir=str(d), prefix="D/draws/draw9", partial=False)
    with pytest.raises(SystemExit, match="write-once"):
        X.run_upload(types.SimpleNamespace(resume=False, **args))
    assert X.run_upload(types.SimpleNamespace(resume=True, **args)) == 0 and store.get("D/draws/draw9/control.json") == b"control.json"
    store.put("D/draws/draw9/run-Rp0.json", b"other")
    (tmp_path / "s" / "D/draws/draw9/control.json").unlink()
    with pytest.raises(SystemExit, match="other bytes"):
        X.run_upload(types.SimpleNamespace(resume=True, **args))
    assert not store.exists("D/draws/draw9/control.json")


def test_the_start_marker_checks_again_after_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    monkeypatch.setattr(X, "rule_sha256", lambda: DECLARED)
    monkeypatch.setattr(X.P, "environment", lambda: PLACE)
    from signtranslator.data.text_motion_dataset import DirectoryStore
    real_put = DirectoryStore.put

    def racing_put(self, key, payload):                                        # another run of pod 0 writes its marker at the same moment
        if "/started/" in key and "T060000Z" not in key:
            real_put(self, f"D/started/v1-{DIGEST}-20261222T060000Zp0.json", json.dumps(dict(code_digest=DIGEST, environment=PLACE)).encode())
        return real_put(self, key, payload)
    monkeypatch.setattr(DirectoryStore, "put", racing_put)
    with pytest.raises(SystemExit, match="at the same time"):
        X.run_start(types.SimpleNamespace(store=f"dir:{tmp_path / 's'}", prefix="D", run=RUN0, out_dir=str(tmp_path / "o")))


def test_each_pod_stops_only_on_a_void(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "code_digest", lambda: DIGEST)
    store = store_at(tmp_path)
    X.check_others(store, "D", RUN0)
    marker(store, "20261222T050000Zp1")                                         # the other pod's run started and stopped without a log:
    store.put(f"D/partial/20261222T050000Zp1/plan.json", b"{}")                 # a failure of pod 1 does not stop pod 0 (no deadlock)
    X.check_others(store, "D", RUN0)
    X.check_others(store, "D", "20261222T050000Zp1")
    assert not hasattr(X, "run_mark_failed") and "failed" not in X.KEPT_FOLDERS
    store.put(f"D/void/draw25-{DIGEST}.json", b"{}")
    for run in (RUN0, "20261222T050000Zp1"):
        with pytest.raises(SystemExit, match="void"):
            X.check_others(store, "D", run)


@pytest.mark.parametrize("where", ["D/draws/draw23/control.json", "D/partial/20261222T050000Zp1/draw25/control.json",
                                   "D/partial/20261222T050000Zp0/draw9/control.json"])
@pytest.mark.parametrize("field,value", [("code_digest", "c" * 64), ("environment", dict(PLACE, gpu="NVIDIA A40")), ("environment", None)])
def test_preflight_refuses_a_stored_control_from_other_code_or_place(tmp_path, monkeypatch, where, field, value):
    monkeypatch.setattr(X, "rule_sha256", lambda: DECLARED)
    store = store_at(tmp_path)
    store.put("D/draws/draw22/control.json", json.dumps(dict(code_digest=DIGEST, environment=PLACE)).encode())   # same code and place: fine
    X.check_rerun(store, "D", 0, DIGEST, PLACE, None, tmp_path / "o0")
    body = dict(code_digest=DIGEST, environment=PLACE)
    body[field] = value
    store.put(where, json.dumps(body).encode())
    if where.startswith("D/partial/"):
        store.put(where.replace("control.json", f"run-{where.split('/')[2]}-shard0.json"), b"{}")
    with pytest.raises(SystemExit, match="other code or in another environment"):
        X.check_rerun(store, "D", 0, DIGEST, PLACE, "pod abcdefgh12 gone", tmp_path / "o1", (), ())


def test_recovery_refuses_a_stored_control_by_other_code_and_keeps_a_stored_miss_void(tmp_path, monkeypatch):
    store, files = recover_setup(tmp_path, monkeypatch)
    for name, data in files.items():
        store.put(f"D/partial/{RUN0}/draw11/{name}", data)
    source = f"partial/{RUN0}/draw11"
    miss = dict(reproduced=False, rule_sha256=DECLARED, code_digest=DIGEST, environment=PLACE)
    store.put(f"D/partial/{RUN0}/draw11/control.json", json.dumps(miss).encode())
    _, pre = preflight(tmp_path, store, [source])
    assert recover(tmp_path, source, pre) == 3                                   # N11: a stored control miss stays void
    assert json.loads(store.get("D/draws/draw11/control.json"))["reproduced"] is False
    store2, files2 = recover_setup(tmp_path / "b", monkeypatch)
    for name, data in files2.items():
        store2.put(f"D/partial/{RUN0}/draw11/{name}", data)
    other = dict(miss, reproduced=True, code_digest="c" * 64)
    store2.put(f"D/partial/{RUN0}/draw11/control.json", json.dumps(other).encode())
    (tmp_path / "b" / "o").mkdir(parents=True)
    (tmp_path / "b" / "o" / "preflight.json").write_text(json.dumps(dict(declared_rule_sha256=DECLARED, recover=[source])))
    with pytest.raises(SystemExit, match="written by other code"):
        recover(tmp_path / "b", source, tmp_path / "b" / "o" / "preflight.json")


def test_last_modified_reads_an_r2_store_whose_client_is_a_property():
    """R2Store.s3 is a property returning the boto3 client (not a method): calling it raised TypeError on the pods' plan step."""
    from datetime import datetime, timezone

    class Client:
        def head_object(self, Bucket, Key):
            assert (Bucket, Key) == ("bkt", "some/key")
            return {"LastModified": datetime(2026, 12, 22, 1, 2, 3, tzinfo=timezone.utc)}

    class R2Like:
        bucket = "bkt"

        @property
        def s3(self):
            return Client()

    assert X.last_modified(R2Like(), "some/key") == "2026-12-22T01:02:03Z"
    from signtranslator.data.text_motion_dataset import R2Store
    assert isinstance(R2Store.__dict__["s3"], property)      # the real store's client is a property, as the fake's
