"""Clean retrain stage 1b: the declared rule (``clean_tok_s1b_check.decide``), the selection (``select_from``), the d2
canary and the health verdict (``clean_tok_health.healthy``), each condition flipped adversarially and at its boundary."""
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = load("clean_tok_s1b_check")
H = load("clean_tok_health")
CH = ("body", "left_hand", "right_hand", "face", "blink", "head_rotation")


def healthy_row(key, step, loss, ok=True):
    return dict(key=key, sha256=key * 8, step=step, val_loss=loss, health=dict(healthy=ok))


def selection():
    rows = [healthy_row("a", 4000, .20, ok=False), healthy_row("b", 6000, .21), healthy_row("c", 2000, .25)]
    return dict(declared=True, rows=rows, selected=dict(key="b", sha256="b" * 8, step=6000, val_loss=.21), _sha256="SEL")


def errors(scale=1.):
    return {k: .02 * (i + 1) * scale for i, k in enumerate(CH)}


def channel_set(ratio=1.):
    return {"b16": {"rt_d2": errors(), "rt_clean": errors(ratio)}, "b1": {"rt_d2": errors(), "rt_clean": errors(ratio)}}


def good_read(seed=0):
    rng = np.random.default_rng(seed)
    n = 240
    real = rng.normal(2., .3, n)
    words = 552
    refs = [f"sentence number {i} is here" for i in range(n)]
    corpora = ["asllvd-text-v1"] * 411 + ["rit-text-r6"] * 141
    top = list(rng.random(words) < .75)
    return dict(
        declared_read=True, pins={p: True for p in S.PINS}, selection_sha256="SEL",
        candidate=dict(key="b", sha256="b" * 8, step=6000),
        sentences=dict(signs=[f"s{i}" for i in range(n)], groups=["c01"] * 105 + ["c03"] * 107 + ["c05"] * 28,
                       references=refs, hypotheses={f: list(refs) for f in ("real", "blank", "rt_d2", "rt_clean")},
                       nll=dict(real=list(real), blank=list(real + .3), rt_d2=list(real + .1),
                                rt_clean=list(real + .1 + rng.normal(0, .01, n)))),
        canary={f: dict(reproduced=True) for f in ("real", "blank", "rt_d2")},
        canary_d2=dict(channels_reproduced=True, top5_reproduced=True),
        words=dict(signs=[f"w{i}" for i in range(words)], corpora=corpora, labels=["x"] * words,
                   top1={f: list(top) for f in ("real", "rt_d2", "rt_clean")}, top5={f: list(top) for f in ("real", "rt_d2", "rt_clean")}),
        plans_clips=412,
        channels={"d20": channel_set(), "asllvd-text-v1": channel_set(1.05), "rit-text-r6": channel_set(1.1),
                  "asllrp-dai2-plan-v2": channel_set(1.2)},
        padding={s: dict(rt_clean=dict(padding_ratio=1.0, batch_ratio=.98), rt_d2=dict(padding_ratio=1.0, batch_ratio=.97))
                 for s in ("d20", "asllvd-text-v1", "rit-text-r6", "asllrp-dai2-plan-v2")},
        _sha256="READ")


def outcome(read, sel=None, **kw):
    return S.decide(read, sel or selection(), **kw)["outcome"]


def test_a_good_read_is_go_and_reports_every_condition():
    v = S.decide(good_read(), selection())
    assert v["outcome"] == "GO" and not v["void"]
    assert set(v["conditions"]) == {"primary_likelihood", "bleu", "words_top5", "channels_G3", "channels_G4", "channels_G4p",
                                    "padding_health"}
    assert v["conditions"]["channels_G4p"]["value"]["b1"]["face"] == 1.2


def test_no_healthy_checkpoint_is_stop_without_a_read():
    sel = selection()
    sel["selected"] = None
    v = S.decide(None, sel)
    assert v["outcome"] == "STOP" and "no healthy" in v["reason"]


def test_a_selection_without_a_read_is_void():
    assert S.decide(None, selection())["outcome"] == "VOID"


def test_smoke_selections_and_reads_are_never_verdicts():
    read, sel = good_read(), selection()
    read["declared_read"] = False
    with pytest.raises(SystemExit, match="never a verdict"):
        S.decide(read, sel)
    sel["declared"] = False
    with pytest.raises(SystemExit, match="never a verdict"):
        S.decide(good_read(), sel)
    assert S.decide(read, sel, smoke=True)["outcome"] in ("GO", "STOP", "VOID")


def mutate(path, value):
    def apply(read):
        node = read
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = value(node[path[-1]]) if callable(value) else value
        return read
    return apply


@pytest.mark.parametrize("name, change", [
    ("primary", lambda r: mutate(["sentences", "nll", "rt_clean"], lambda x: [v + .03 for v in x])(r)),
    ("bleu", lambda r: mutate(["sentences", "hypotheses", "rt_clean"], lambda x: ["zz"] * len(x))(r)),
    ("asllvd words", lambda r: mutate(["words", "top5", "rt_clean"], lambda x: [False] * 100 + x[100:])(r)),
    ("all words", lambda r: mutate(["words", "top5", "rt_clean"], lambda x: x[:411] + [False] * 141)(r)
     if sum(r["words"]["top5"]["rt_d2"][411:]) >= 30 else pytest.skip("too few RIT hits")),
    ("G3 b16", lambda r: mutate(["channels", "d20", "b16", "rt_clean", "face"], lambda x: x * 1.41)(r)),
    ("G3 b1", lambda r: mutate(["channels", "d20", "b1", "rt_clean", "blink"], lambda x: x * 1.41)(r)),
    ("G4 b16", lambda r: mutate(["channels", "asllvd-text-v1", "b16", "rt_clean", "face"], lambda x: x * 1.34)(r)),
    ("G4 b1", lambda r: mutate(["channels", "asllvd-text-v1", "b1", "rt_clean", "body"], lambda x: x * 1.34)(r)),
    ("G4p b16", lambda r: mutate(["channels", "asllrp-dai2-plan-v2", "b16", "rt_clean", "face"], lambda x: x * 1.17)(r)),
    ("G4p b1", lambda r: mutate(["channels", "asllrp-dai2-plan-v2", "b1", "rt_clean", "blink"], lambda x: x * 1.17)(r)),
    ("padding asllvd", lambda r: mutate(["padding", "asllvd-text-v1", "rt_clean", "padding_ratio"], 1.11)(r)),
    ("padding plans", lambda r: mutate(["padding", "asllrp-dai2-plan-v2", "rt_clean", "padding_ratio"], 1.5)(r)),
    ("batch d20", lambda r: mutate(["padding", "d20", "rt_clean", "batch_ratio"], 1.101)(r)),
    ("batch nan", lambda r: mutate(["padding", "d20", "rt_clean", "batch_ratio"], float("nan"))(r)),
])
def test_each_condition_alone_turns_go_into_stop(name, change):
    read = change(good_read())
    v = S.decide(read, selection())
    assert v["outcome"] == "STOP", (name, v["void"], {k: c["passed"] for k, c in (v["conditions"] or {}).items()})


def test_boundaries_pass_at_the_limit_and_report_only_sets_never_decide():
    read = good_read()
    read["channels"]["asllrp-dai2-plan-v2"]["b16"]["rt_clean"]["face"] = read["channels"]["asllrp-dai2-plan-v2"]["b16"]["rt_d2"]["face"] * 1.4
    read["padding"]["d20"]["rt_clean"].update(padding_ratio=1.10, batch_ratio=1.10)
    read["channels"]["rit-text-r6"] = channel_set(3.)                                   # RIT is report only
    read["padding"]["rit-text-r6"]["rt_clean"]["padding_ratio"] = 9.                    # so is its padding
    assert outcome(read) == "GO"


@pytest.mark.parametrize("name, change", [
    ("pin", lambda r: mutate(["pins", "cand_healthy_recheck"], False)(r)),
    ("pin missing", lambda r: r["pins"].pop("cand_init_is_s8c") and r),
    ("canary", lambda r: mutate(["canary", "rt_d2", "reproduced"], False)(r)),
    ("canary incomplete", lambda r: r["canary"].pop("blank") and r),
    ("d2 canary channels", lambda r: mutate(["canary_d2", "channels_reproduced"], False)(r)),
    ("d2 canary top5", lambda r: mutate(["canary_d2", "top5_reproduced"], False)(r)),
    ("plans count", lambda r: mutate(["plans_clips"], 411)(r)),
    ("word count", lambda r: mutate(["words", "corpora"], lambda x: x[:-1] + ["asllvd-text-v1"])(r)),
    ("selection sha", lambda r: mutate(["selection_sha256"], "OTHER")(r)),
    ("candidate not selected", lambda r: mutate(["candidate", "key"], "c")(r)),
    ("channel missing", lambda r: r["channels"]["d20"]["b1"]["rt_clean"].pop("face") and r),
    ("d2 error zero", lambda r: mutate(["channels", "asllrp-dai2-plan-v2", "b16", "rt_d2", "face"], 0.)(r)),
    ("non-finite nll", lambda r: mutate(["sentences", "nll", "rt_clean"], lambda x: [float("nan")] + x[1:])(r)),
    ("instrument", lambda r: mutate(["sentences", "nll", "blank"], lambda x: list(np.asarray(r["sentences"]["nll"]["real"]) - .01))(r)),
    ("malformed", lambda r: r.pop("padding") and r),
    ("sentence count", lambda r: [r["sentences"][k].pop() for k in ("signs", "groups", "references")] and
     [r["sentences"]["hypotheses"][f].pop() for f in r["sentences"]["hypotheses"]] and
     [r["sentences"]["nll"][f].pop() for f in r["sentences"]["nll"]] and r),
])
def test_each_void_condition_voids(name, change):
    read = change(good_read())
    assert outcome(read) == "VOID", name


def test_a_selection_that_is_not_the_declared_rule_voids_the_read():
    sel = selection()
    sel["selected"] = dict(key="a", sha256="a" * 8, step=4000, val_loss=.20)          # the unhealthy lower-loss one
    read = good_read()
    read["candidate"]["key"] = "a"
    assert outcome(read, sel) == "VOID"
    sel = selection()
    sel["rows"][1]["health"]["healthy"] = False                                        # then c (2000) is the first healthy
    assert outcome(good_read(), sel) == "VOID"


def test_select_from_orders_by_loss_then_step_and_skips_unhealthy_and_non_finite():
    rows = [healthy_row("nan", 1, float("nan")), healthy_row("none", 2, None), healthy_row("bad", 3, .1, ok=False),
            healthy_row("late", 9, .2), healthy_row("early", 5, .2), healthy_row("worse", 4, .3)]
    assert S.select_from(rows)["key"] == "early"
    assert S.select_from([healthy_row("bad", 3, .1, ok=False)]) is None
    assert S.select_from([]) is None


def stage1_like():
    d20, asl = errors(), errors(1.3)
    return dict(channels=dict(rt_d2=d20), channels_words={"asllvd-text-v1": dict(rt_d2=asl)},
                words=dict(signs=["a", "b", "c"], corpora=["asllvd-text-v1"] * 3, top5=dict(rt_d2=[True, False, True])))


def test_the_d2_canary_reproduces_within_its_tolerance_and_fails_outside_it():
    s1 = stage1_like()
    now = {"d20": {"b16": {"rt_d2": dict(s1["channels"]["rt_d2"])}},
           "asllvd-text-v1": {"b16": {"rt_d2": dict(s1["channels_words"]["asllvd-text-v1"]["rt_d2"])}}}
    ok = S.d2_canary(now, [True, False, True], ["a", "b", "c"], ["asllvd-text-v1"] * 3, s1)
    assert ok["channels_reproduced"] and ok["top5_reproduced"]
    now["d20"]["b16"]["rt_d2"]["face"] *= 1 + 9e-4
    assert S.d2_canary(now, [True, False, True], ["a", "b", "c"], ["asllvd-text-v1"] * 3, s1)["channels_reproduced"]
    now["d20"]["b16"]["rt_d2"]["face"] *= 1.002
    assert not S.d2_canary(now, [True, False, True], ["a", "b", "c"], ["asllvd-text-v1"] * 3, s1)["channels_reproduced"]
    assert not S.d2_canary(now, [True, True, True], ["a", "b", "c"], ["asllvd-text-v1"] * 3, s1)["top5_reproduced"]
    assert not S.d2_canary(now, [True, False, True], ["b", "a", "c"], ["asllvd-text-v1"] * 3, s1)["top5_reproduced"]


def measures(outlier=20., zero=4., padding=1.0, batch=1.0):
    return dict(codebook=dict(outlier_ratio=outlier), zero=dict(zero_ratio=zero), padding=dict(padding_ratio=padding),
                batch=dict(batch_ratio=batch))


@pytest.mark.parametrize("field, limit", [("outlier", H.OUTLIER_RATIO_LIMIT), ("zero", H.ZERO_RATIO_LIMIT),
                                          ("padding", H.PADDING_RATIO_LIMIT), ("batch", H.BATCH_RATIO_LIMIT)])
def test_health_passes_at_each_limit_and_fails_above_it_or_when_non_finite(field, limit):
    assert H.healthy(measures(**{field: limit}))["healthy"]
    bad = H.healthy(measures(**{field: limit * 1.001}))
    assert not bad["healthy"] and bad["failed"] == [f"{field}_ratio"]
    assert not H.healthy(measures(**{field: float("nan")}))["healthy"]
    assert not H.healthy(measures(**{field: float("inf")}))["healthy"]


def test_the_health_clips_are_never_judge_clips_and_are_a_fixed_draw():
    manifest = dict(records=[dict(corpus=c, partition=p, sign=f"{c}-{p}-{i}") for c, p, _ in H.HEALTH_SAMPLE for i in range(40)]
                    + [dict(corpus="asllvd-text-v1", partition="val", sign=f"judge-{i}") for i in range(40)]
                    + [dict(corpus="asllrp-dai2-plan-v2", partition="val", sign=f"plan-judge-{i}") for i in range(40)])
    a, b = H.health_records(manifest), H.health_records(copy.deepcopy(manifest))
    assert [r["sign"] for r in a] == [r["sign"] for r in b] and len(a) == sum(n for *_, n in H.HEALTH_SAMPLE)
    assert not any("judge" in r["sign"] for r in a)
    assert {(r["corpus"], r["partition"]) for r in a} == {(c, p) for c, p, _ in H.HEALTH_SAMPLE}
    assert all(p != "val" or c == "how2sign-two-view-text-v1" for c, p, _ in H.HEALTH_SAMPLE)


def test_the_declared_arguments_are_d2s_plus_the_guards_and_s8c():
    differ = {k for k in S.D2C1B_ARGS if S.D2C1B_ARGS[k] != S.K.D2C_ARGS.get(k)}
    assert differ == {"skip_grad_spikes", "defer_codebook_updates", "skip_commitment_spikes", "codebook_write_cap",
                      "init_key", "init_sha256"}
    assert S.D2C1B_ARGS["skip_grad_spikes"] == 8. and S.D2C1B_ARGS["skip_commitment_spikes"] == 20.
    assert S.D2C1B_ARGS["init_key"] == S.S8C[0] and S.MARGIN_NATS == -.024 and S.CHANNEL_RATIO == 1.4
    assert S.BLEU_MARGIN == -.5 and S.WORD_MARGIN == -.05
