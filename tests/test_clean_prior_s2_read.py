"""The stage-2 read (scripts/clean_prior_s2_read.py): ``decide`` against every condition of the draft rule, the void
checks, the paired word conditions and the sentence conditions on synthetic shards; adversarial cases at each limit."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load():
    import os
    path = os.environ.get("CLEAN_PRIOR_S2_READ_UNDER_TEST") or ROOT / "scripts/clean_prior_s2_read.py"     # the mutant harness
    spec = importlib.util.spec_from_file_location("clean_prior_s2_read", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = load()


def passing() -> dict:
    wa = {f"{a}/{rate}/{side}": dict(level=1., ci95=[1., 1.1], span=list(R.SPAN[rate][side]), inside=True)
          for a in R.ARMS for rate in ("raw", "3hz") for side in ("pooled", "left", "right")}
    b = lambda lo, t=None: dict(mean=lo + .01, two_way_lower=lo, t_lower=lo if t is None else t)   # noqa: E731
    return dict(canaries_pass=True, pins_pass=True, draws=len(R.S_DRAWS), missing=dict(overall=0., worst_draw=0.), frames_differ=0,
                words_complete=True,
                P=b(-.01), A=b(.05), G1=dict(lower_adjusted=-.2), G2=b(0.), G3_own=b(.1), G3_paired=b(-.01), WA=wa,
                W1=dict(lo=-.01), W2=dict(hi=.02), N=dict(face_rms=dict(lo=.9, hi=1.1), blink_rate=dict(lo=.9, hi=1.1)))


def test_all_pass_is_go_parity():
    assert R.decide(passing())["outcome"] == "GO-PARITY"


@pytest.mark.parametrize("mut", [
    lambda c: c["P"].update(two_way_lower=-.024), lambda c: c["P"].update(t_lower=-.0241),
    lambda c: c["G3_paired"].update(two_way_lower=-.03)])
def test_parity_failure_alone_is_go_adequate(mut):
    c = passing(); mut(c)
    out = R.decide(c)
    assert out["outcome"] == "GO-ADEQUATE" and set(out["failed"]) <= {"P", "G3_paired"}


@pytest.mark.parametrize("name,mut", [
    ("A", lambda c: c["A"].update(two_way_lower=0.)), ("A", lambda c: c["A"].update(t_lower=-1e-9)),
    ("G1", lambda c: c["G1"].update(lower_adjusted=-.5000001)),
    ("G2", lambda c: c["G2"].update(two_way_lower=-.02)),
    ("G3_own", lambda c: c["G3_own"].update(two_way_lower=0.)), ("G3_own", lambda c: c["G3_own"].update(t_lower=-.1)),
    ("WA", lambda c: c["WA"]["C/3hz/left"].update(inside=False)),
    ("W1", lambda c: c["W1"].update(lo=-.05)), ("W2", lambda c: c["W2"].update(hi=.0500001)),
    ("N", lambda c: c["N"]["blink_rate"].update(hi=1.41)), ("N", lambda c: c["N"]["face_rms"].update(lo=1 / 1.41)),
    ("N", lambda c: c["N"]["face_rms"].update(lo=None))])
def test_any_adequacy_failure_is_stop(name, mut):
    c = passing(); mut(c)
    out = R.decide(c)
    assert out["outcome"] == "STOP" and name in out["failed"]


def test_limits_are_inclusive_exactly_where_the_rule_says():
    c = passing(); c["G1"]["lower_adjusted"] = -.5; c["W2"]["hi"] = .05
    c["N"]["face_rms"].update(lo=1 / 1.4, hi=1.4)
    assert R.decide(c)["outcome"] == "GO-PARITY"


def test_w_outside_the_span_does_not_decide():
    c = passing()
    for k in c["WA"]:
        if k.startswith("W/"):
            c["WA"][k]["inside"] = False
    assert R.decide(c)["outcome"] == "GO-PARITY"


@pytest.mark.parametrize("mut,reason", [
    (lambda c: c.update(canaries_pass=False), "canary"), (lambda c: c.update(pins_pass=False), "pin"),
    (lambda c: c.update(draws=len(R.S_DRAWS) - 1), "fewer than"), (lambda c: c["missing"].update(overall=.0101), "missing"),
    (lambda c: c["missing"].update(worst_draw=.051), "missing")])
def test_void_checks(mut, reason):
    c = passing(); mut(c)
    out = R.decide(c)
    assert out["outcome"] == "VOID" and any(reason in v for v in out["void"])


def test_missing_at_the_limits_is_not_void():
    c = passing(); c["missing"] = dict(overall=.01, worst_draw=.05)
    assert R.decide(c)["outcome"] == "GO-PARITY"


def test_t_lower_is_one_sided_975():
    from scipy import stats
    x = np.array([.1, .2, .3, .4])
    assert R.t_lower(x) == pytest.approx(.25 - stats.t.ppf(.975, 3) * x.std(ddof=1) / 2)


def shard(seed, n=40, shift_c=0., empty=()):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        base = dict(own=-4 + rng.normal(0, .3), deranged=-4.5 + rng.normal(0, .3), blank_own=-4.2, recall=rng.random(),
                    hypothesis="the cat", wrist={"raw": {"pooled": 1.2, "left": 1.2, "right": 1.2},
                                                 "3hz": {"pooled": 1., "left": 1., "right": 1.}})
        c = dict(base, own=base["own"] + shift_c)
        rows.append(dict(i=i, id=f"s{i}", video=f"v{i // 2}", empty=i in empty, text="the cat sat",
                         C=None if i in empty else c, W=None if i in empty else dict(base)))
    return dict(rows=rows)


def test_sentence_conditions_pair_per_caption_and_drop_empty_captions():
    shards = [shard(k, shift_c=-.1, empty=(3,)) for k in range(4)]
    c = R.sentence_conditions(shards)
    assert c["captions"] == 39 and c["empty"] == 1
    assert c["P"]["mean"] == pytest.approx(-.1, abs=1e-9)            # paired: the shared noise cancels exactly
    assert c["P"]["two_way_lower"] == pytest.approx(-.1, abs=1e-9)
    assert c["WA"]["C/raw/pooled"]["inside"] and (c["missing"]["overall"], c["missing"]["worst_draw"]) == (0., 0.)
    shards[0]["rows"][5]["C"]["own"] = None
    c2 = R.sentence_conditions(shards)
    assert c2["missing"]["worst_draw"] == pytest.approx(1 / 39)             # C alone: 1 of 39 in that draw ("either arm")
    assert c2["missing"]["per_arm"]["W"]["overall"] == 0.


def test_a_wrist_outside_the_span_fails_wa_for_that_arm():
    shards = [shard(k) for k in range(3)]
    for sh in shards:
        for r in sh["rows"]:
            r["C"] = dict(r["C"], wrist={"raw": {"pooled": 1.7, "left": 1.2, "right": 1.2}, "3hz": {"pooled": 1., "left": 1., "right": 1.}})
    c = R.sentence_conditions(shards)
    assert not c["WA"]["C/raw/pooled"]["inside"] and c["WA"]["W/raw/pooled"]["inside"]


def word_world(copying_c: bool):
    rng = np.random.default_rng(0)
    entries = [f"e{k}" for k in range(12)]
    refs, rows_ref = [], {}
    clip = {}
    for e in entries:
        for j in range(2):
            sign = f"{e}-{j}"
            x = rng.normal(0, 1, (10, 4)) + (hash(e) % 7)
            clip[sign] = x
            refs.append(dict(sign=sign, corpus="asllvd-text-v1", entry=e))
            rows_ref[sign] = dict(real=x.tolist(), rt=(x + rng.normal(0, .05, x.shape)).tolist())
    ref = {a: dict(rows=rows_ref) for a in R.ARMS}
    words = {}
    for a in R.ARMS:
        words[a] = {}
        for e in entries:
            feats = []
            for j in range(4):
                if a == "C" and copying_c:
                    feats.append(clip[f"{e}-0"].tolist())                        # an exact copy of a train clip
                else:
                    feats.append((clip[f"{e}-0"] + rng.normal(0, 3, (10, 4))).tolist())
            words[a][e] = dict(ranks=[1, 3, 9, 2], features=feats, face_rms=[.7, .8, .75, .7], blink_rate=[.5, .6, .4, .5])
    return words, ref, dict(references=refs)


def test_word_conditions_paired_and_copying_detected():
    words, refs, ent = word_world(False)
    c = R.word_conditions(words, refs, ent)
    assert c["W1"]["mean"] == 0. and c["N"]["face_rms"]["ratio"] == pytest.approx(1.)
    assert c["W2"]["hi"] <= R.W2_LIMIT
    words, refs, ent = word_world(True)
    c2 = R.word_conditions(words, refs, ent)
    assert c2["W2"]["c_share"] == 1. and c2["W2"]["hi"] > R.W2_LIMIT


def _dry(**env):
    import os
    import subprocess
    r = subprocess.run(["bash", str(ROOT / "runpod/fleet/clean_prior_s2_read.sh")], env=dict(os.environ, DRY_RUN="1", **env),
                       capture_output=True, text=True)
    return r.returncode, r.stdout


def test_pod_script_phases():
    code, out = _dry(S2_PHASE="sentences", S2_DRAW="301", C_KEY="training-runs/p/checkpoints/step-00021000.pt", C_SHA256="a" * 64)
    toks = out.split()
    assert code == 0 and toks[:3] == ["python", "scripts/clean_prior_s2_read.py", "sentences"]
    assert "--draw" in toks and "301" in toks and "--c-key" in toks and toks[toks.index("--prefix") + 1].endswith("clean-prior-s2")
    code, out = _dry(S2_PHASE="words", S2_ARM="W", S2_SHARD="1", S2_SHARDS="4")
    assert code == 0 and "--c-key" not in out and "--shards" in out
    code, out = _dry(S2_PHASE="sentences", S2_DRAW="301", SMOKE="3", SMOKE_STAMP="x", C_KEY="k", C_SHA256="b" * 64)
    assert code == 0 and "/smoke/x" in out
    assert _dry(S2_PHASE="sentences")[0] != 0                         # no draw
    assert _dry(S2_PHASE="words")[0] != 0                             # no arm
    assert _dry(S2_PHASE="sentences", S2_DRAW="301")[0] != 0          # no C


def test_main_refuses_a_smoke_outside_a_smoke_prefix_and_a_full_run_with_a_stand_in_mix():
    with pytest.raises(SystemExit, match="smoke prefix"):
        R.main(["entries", "--smoke", "3"])
    with pytest.raises(SystemExit, match="smoke only"):
        R.main(["entries", "--c-mix-sha256", "c" * 64])
    with pytest.raises(SystemExit, match="needs --c-key"):
        R.main(["sentences", "--draw", "301"])


def test_declared_draw_ranges_are_24_and_disjoint():
    assert R.S_DRAWS == tuple(range(301, 325)) and R.W_DRAWS == tuple(range(325, 341))
    assert not set(R.S_DRAWS) & set(R.W_DRAWS) and len(R.W_DRAWS) == R.WORD_SAMPLES


def _checks():
    spec = importlib.util.spec_from_file_location("clean_prior_s2_checks", ROOT / "scripts/clean_prior_s2_checks.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_c1_c2_word_check_needs_the_pinned_list_and_the_threshold():
    import json
    K = _checks()
    pinned = json.loads((ROOT / "reports/clean_retrain_s2_c1c2_words.json").read_text())
    rows = [dict(word=w["label"]) for w in pinned["words"]]
    ok = dict(per_word=rows, top5=dict(free_run=.64))
    assert K.word_check(ok, "c1", pinned)["passes"] and not K.word_check(dict(ok, top5=dict(free_run=.6399)), "c1", pinned)["passes"]
    assert K.word_check(dict(ok, top5=dict(free_run=.6267)), "c2", pinned)["passes"]
    assert not K.word_check(dict(ok, per_word=rows[1:]), "c1", pinned)["passes"]           # another list: no pass


def test_health_flags_nonfinite_and_a_50_step_spike_run():
    K = _checks()
    base = [dict(step=i + 1, loss=1., grad_norm=1.) for i in range(300)]
    assert K.health(base)["passes"]
    spikes = [dict(e, grad_norm=9.) if 200 <= i < 250 else e for i, e in enumerate(base)]
    assert not K.health(spikes)["passes"] and K.health(spikes)["longest_spike_run"] >= 50
    short = [dict(e, grad_norm=9.) if 200 <= i < 249 else e for i, e in enumerate(base)]
    assert K.health(short)["passes"]
    assert not K.health(base[:10] + [dict(step=11, loss=float("nan"), grad_norm=1.)])["passes"]


def test_exposure_wrapper_supplies_the_refit_gains_without_editing_exposure_diagnostic(monkeypatch):
    import sys
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    spec = importlib.util.spec_from_file_location("clean_prior_s2_exposure", ROOT / "scripts/clean_prior_s2_exposure.py")
    W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W)
    import evaluate_text_to_motion as E
    import exposure_diagnostic as X
    seen = {}

    def fake_main(argv):
        from evaluate_text_to_motion import accepted_decoder_gains
        seen["argv"], seen["gains"] = argv, accepted_decoder_gains(None, "k")
        return 0
    monkeypatch.setattr(X, "main", fake_main)
    monkeypatch.setattr(E, "accepted_decoder_gains", E.accepted_decoder_gains)      # restored after the test
    assert W.main(["--checkpoint-key", "c", "--gains", "body=1.1431,left_hand=1.1536,right_hand=1.127"]) == 0
    assert seen["argv"] == ["--checkpoint-key", "c"] and seen["gains"] == {"body": 1.1431, "left_hand": 1.1536, "right_hand": 1.127}
    with pytest.raises(SystemExit):
        W.main(["--checkpoint-key", "c"])
    with pytest.raises(SystemExit):
        W.parse_gains("face=2")


def test_missing_in_one_arm_is_judged_per_arm_not_averaged():
    shards = [shard(k, n=200) for k in range(2)]
    for i in range(3):                                                       # C misses 3 of 200 in both draws: 1.5%
        for sh in shards:
            sh["rows"][i]["C"]["own"] = None
    c = R.sentence_conditions(shards)
    assert c["missing"]["overall"] == pytest.approx(.015)
    cond = passing(); cond["missing"] = c["missing"]
    assert R.decide(cond)["outcome"] == "VOID"


def test_a_missing_reading_is_dropped_for_both_arms():
    shards = [shard(k, shift_c=-.1) for k in range(3)]
    shards[0]["rows"][4]["W"]["own"] = None                                 # W missing: C's reading there must not count
    shards[0]["rows"][4]["C"]["own"] = 100.
    c = R.sentence_conditions(shards)
    assert c["A"]["mean"] < 10 and c["P"]["mean"] == pytest.approx(-.1, abs=1e-9)


@pytest.mark.parametrize("key,value,reason", [("frames_differ", 1, "frame counts"), ("words_complete", False, "word read")])
def test_more_void_checks(key, value, reason):
    c = passing(); c[key] = value
    out = R.decide(c)
    assert out["outcome"] == "VOID" and any(reason in v for v in out["void"])


def test_frames_differ_counts_caption_draws():
    shards = [shard(k) for k in range(2)]
    for sh in shards:
        for r in sh["rows"]:
            r["C"]["frames"] = r["W"]["frames"] = 50
    shards[1]["rows"][7]["C"]["frames"] = 51
    assert R.sentence_conditions(shards)["frames_differ"] == 1


def test_pin_checks_catch_each_mismatch():
    ent = dict(s_sha256=R.S_SHA256, clean_model=R.CLEAN_MODEL, r_clean={})
    gC, gW = R.refit_gains(), dict(R.D2_GAINS)
    prov = dict(c_key=R.C_KEY, c_sha256="a" * 64, code_digest="d")
    shards = [dict(gains=dict(C=gC, W=gW), **prov)]
    refs = dict(C=dict(prov), W=dict(prov, c_key=None, c_sha256=None))
    wm = dict(C=[dict(gains=gC, **prov)], W=[dict(gains=gW, **dict(prov, c_key=None, c_sha256=None))])
    base = R.pin_checks(ent, shards, refs, wm, smoke=False)
    assert base["s_set"] and base["stage2_model"] and base["gains_c"] and base["gains_w"] and base["one_c"] and base["one_code_digest"]
    assert not base["r_clean"]                                                # {} is not r-clean
    other_c = copy.deepcopy(wm); other_c["C"][0]["c_sha256"] = "b" * 64
    assert not R.pin_checks(ent, shards, refs, other_c, smoke=False)["one_c"]
    leg1 = [dict(shards[0], c_key="training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00020000.pt")]
    refs1 = dict(C=dict(refs["C"], c_key=leg1[0]["c_key"]), W=refs["W"])
    wm1 = dict(C=[dict(wm["C"][0], c_key=leg1[0]["c_key"])], W=wm["W"])
    assert not R.pin_checks(ent, leg1, refs1, wm1, smoke=False)["one_c"]       # not leg 2's step 21000
    assert R.pin_checks(ent, leg1, refs1, wm1, smoke=True)["one_c"]            # a smoke may use any C
    bad_g = copy.deepcopy(shards); bad_g[0]["gains"]["C"] = dict(gC, body=1.2)
    assert not R.pin_checks(ent, bad_g, refs, wm, smoke=False)["gains_c"]
    bad_d = copy.deepcopy(wm); bad_d["W"][0]["code_digest"] = "e"
    assert not R.pin_checks(ent, shards, refs, bad_d, smoke=False)["one_code_digest"]
