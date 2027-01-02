"""Clean retrain stage 1: the clean-source table, the clean mix builder's leak checks, the trainer's --release-clean
guard and the stop/go rule (``clean_tok_check.decide``), with adversarial cases for each refusal and boundary."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data_engineering import clean_sources as C  # noqa: E402
from signtranslator.data_engineering.corpus_manifest import build_corpus_manifest, canonical_json  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = load("build_clean_tok_mix")
K = load("clean_tok_check")


# ---- the source table -------------------------------------------------------------------------------------------------

def test_clean_corpora_are_releasable_and_never_research_only():
    from signtranslator.generation.recognizer_corpora import RELEASABLE_CORPORA
    assert set(C.TOKENIZER_CORPORA) <= RELEASABLE_CORPORA
    assert not set(C.TOKENIZER_CORPORA) & C.NON_CLEAN_CORPORA
    assert {"youtube-asl-v1", "wlasl-text-r6", "semlex-text-v2", "asl-citizen-video-estimate-v1"} <= C.NON_CLEAN_CORPORA
    assert "How2Sign" in C.licence_line() and "CC BY-NC 4.0" in C.licence_line()
    assert set(C.HOW2SIGN_TRAIN_COMPONENTS).isdisjoint(C.HOW2SIGN_SELECTION_COMPONENTS)
    assert not (set(C.HOW2SIGN_TRAIN_COMPONENTS) | set(C.HOW2SIGN_SELECTION_COMPONENTS)) & set(C.HOW2SIGN_NEVER_COMPONENTS)
    assert "c00" in C.HOW2SIGN_NEVER_COMPONENTS
    assert all("reason" in v and "licence" in v for v in C.ELIGIBLE_LATER.values())


# ---- the builder --------------------------------------------------------------------------------------------------------

H2S_PREFIX = C.state_prefixes(C.HOW2SIGN)[0]
ASLLVD_PREFIX = C.state_prefixes("asllvd-text-v1")[0]
RIT_PREFIX = C.state_prefixes("rit-text-r6")[0]
PLAN_PREFIX = C.state_prefixes("asllrp-dai2-plan-v2")[0]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rec(sign, corpus, partition, prefix, group=None, **extra):
    r = dict(sign=sign, corpus=corpus, partition=partition, text=f"text {sign}", performer_sha256=sha("p" + sign[:3]),
             continuous=dict(status="converted", state_key=f"{prefix}{sign}.npz", state_sha256=sha("state" + sign),
                             available_channels=["body", "head_rotation", "face"], seconds=2.),
             )
    if group is not None:
        r["signer_component"] = group
    r.update(extra)
    from signtranslator.data_engineering.corpus_manifest import KINDS, usable_channels
    r["usable"] = {kind: list(usable_channels(r, kind)) for kind in KINDS}
    return r


def sources():
    yt = "acquisition/2026-10-17-v1/youtube-asl-v1/states/"
    r3c = dict(corpus_id="round3c-mixed-v1", records=[
        rec("h-a", C.HOW2SIGN, "train", H2S_PREFIX, "c02"), rec("h-b", C.HOW2SIGN, "train", H2S_PREFIX, "c02"),
        rec("h-c", C.HOW2SIGN, "train", H2S_PREFIX, "c04"), rec("h-d", C.HOW2SIGN, "val", H2S_PREFIX, "c03"),
        rec("h-e", C.HOW2SIGN, "test", H2S_PREFIX, "c00"), rec("h-f", C.HOW2SIGN, "val", H2S_PREFIX, "c01"),
        rec("v-a", "asllvd-text-v1", "train", ASLLVD_PREFIX), rec("v-b", "asllvd-text-v1", "val", ASLLVD_PREFIX),
        rec("p-a", "asllrp-dai2-plan-v2", "train", PLAN_PREFIX), rec("p-b", "asllrp-dai2-plan-v2", "test", PLAN_PREFIX),
        rec("y-a", "youtube-asl-v1", "train", yt), rec("y-b", "youtube-asl-v1", "monitor", yt)])
    r10 = copy.deepcopy(r3c)
    r10["corpus_id"] = "round10-mixed-v1"
    r10["records"] += [rec("r-a", "rit-text-r6", "train", RIT_PREFIX), rec("r-b", "rit-text-r6", "val", RIT_PREFIX),
                       rec("w-a", "wlasl-text-r6", "train", "acquisition/2026-10-17-v1/derived/wlasl-v0.3/states/")]
    return dict(r3c=r3c, r10=r10)


def build(src=None, extra_non_clean=(), free=("h-d",)):
    src = src or sources()
    d20 = dict(records=[dict(sign=s) for s in free])
    return B.build_manifest(src, dict(r3c="a" * 64, r10="b" * 64), [src["r3c"], src["r10"], *extra_non_clean], d20, None)


def test_builder_keeps_the_clean_core_with_c04_as_selection():
    manifest, provenance = build()
    got = {(r["sign"], r["partition"]) for r in manifest["records"]}
    assert got == {("h-a", "train"), ("h-b", "train"), ("h-c", "val"), ("v-a", "train"), ("p-a", "train"), ("r-a", "train")}
    assert manifest["corpus_id"] == "clean-tok-core-v1" and "How2Sign" in manifest["license"]
    assert provenance["leak_check"]["failures"] == 0
    assert provenance["excluded_in_sources"] == {"wlasl-text-r6": 1, "youtube-asl-v1": 4}
    assert provenance["totals"]["train"]["records"] == 5 and provenance["totals"]["val"]["records"] == 1
    assert [r["sign"] for r in manifest["records"]] == sorted(r["sign"] for r in manifest["records"])
    # canonical bytes load back through the trainer's loader
    from signtranslator.data_engineering.corpus_manifest import load_manifest
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "m.json"
        payload = canonical_json(manifest)
        p.write_bytes(payload + b"\n")
        assert load_manifest(p, expected_sha256=hashlib.sha256(payload).hexdigest())["records"]


@pytest.mark.parametrize("field", ["state_sha256", "state_key"])
def test_a_non_clean_state_under_a_clean_corpus_name_is_refused(field):
    src = sources()
    yt = next(r for r in src["r3c"]["records"] if r["sign"] == "y-a")
    for man in src.values():
        h = next(r for r in man["records"] if r["sign"] == "h-a")
        h["continuous"][field] = yt["continuous"][field]
    with pytest.raises(SystemExit, match="non_clean_content"):
        build(src)


def test_a_state_of_another_non_clean_manifest_is_refused():
    src = sources()
    other = dict(corpus_id="semlex-text-v2", records=[dict(sign="s-a", partition="train",
                                                           continuous=dict(state_key="x/s.npz", state_sha256=sha("statev-a")))])
    with pytest.raises(SystemExit, match="non_clean_content"):
        build(src, extra_non_clean=[other])


def test_an_evaluation_state_reused_in_training_is_refused():
    src = sources()
    for man in src.values():
        v_val = next(r for r in man["records"] if r["sign"] == "v-b")
        v_val["continuous"]["state_sha256"] = sha("statev-a")       # ASLLVD val clip = the train clip's state
    with pytest.raises(SystemExit, match="evaluation_content"):
        build(src)


def test_a_d20_free_clip_is_refused_even_if_it_were_a_train_record():
    with pytest.raises(SystemExit, match="d20_free"):
        build(free=("h-a",))


def leak(records, src=None, free=()):
    src = src or sources()
    return B.leak_check(records, src, B.non_clean_index([src["r3c"], src["r10"]])[:2], B.eval_index(src), set(free))


def test_leak_check_refuses_each_class():
    src = sources()
    good = B.select(src)
    assert leak(good, src)["failures"] == 0
    cases = {
        "corpus": lambda rs: rs.append(dict(next(r for r in src["r10"]["records"] if r["sign"] == "w-a"))),
        "signer": lambda rs: rs.append(dict(next(r for r in src["r3c"]["records"] if r["sign"] == "h-f"), partition="train")),
        "partition": lambda rs: rs.append(dict(next(r for r in src["r3c"]["records"] if r["sign"] == "v-b"))),
        "prefix": lambda rs: rs[0]["continuous"].update(state_key="acquisition/elsewhere/" + rs[0]["sign"]),
        "duplicate_state": lambda rs: rs[1]["continuous"].update(state_sha256=rs[0]["continuous"]["state_sha256"]),
        "not_source_record": lambda rs: rs[0].update(text="changed"),
        "no_state": lambda rs: rs[0].pop("continuous"),
    }
    for name, mutate in cases.items():
        records = copy.deepcopy(good)
        mutate(records)
        with pytest.raises(SystemExit, match=name):
            leak(records, src)


def test_c04_in_train_or_c02_in_val_is_refused():
    src = sources()
    for sign, partition in (("h-c", "train"), ("h-a", "val")):
        records = copy.deepcopy(B.select(src))
        next(r for r in records if r["sign"] == sign)["partition"] = partition
        with pytest.raises(SystemExit, match="signer|not_source_record"):
            leak(records, src)


def test_target_partition_rules():
    t = B.target_partition
    assert t(dict(corpus=C.HOW2SIGN, partition="train", signer_component="c02")) == "train"
    assert t(dict(corpus=C.HOW2SIGN, partition="train", signer_component="c04")) == "val"
    for group in ("c00", "c01", "c03", "c05", None):
        assert t(dict(corpus=C.HOW2SIGN, partition="train", signer_component=group)) is None
    assert t(dict(corpus=C.HOW2SIGN, partition="val", signer_component="c04")) is None
    assert t(dict(corpus="asllvd-text-v1", partition="train")) == "train"
    for p in ("val", "test", "heldout_official"):
        assert t(dict(corpus="rit-text-r6", partition=p)) is None
    assert t(dict(corpus="youtube-asl-v1", partition="train")) is None
    assert t(dict(corpus="wlasl-text-r6", partition="train")) is None


# ---- the trainer's --release-clean guard --------------------------------------------------------------------------------

def clean_store(root: Path, corpus=C.HOW2SIGN, groups=("c02", "c02", "c02", "c04"), partitions=None):
    from tests.test_train_text_to_motion_script import state
    records = []
    for i, group in enumerate(groups):
        s = state(i, 24 + 6 * i)
        path = root / f"states/s{i}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = s.save(path)
        records.append(dict(sign=f"s{i}", text=f"text {i}", corpus=corpus, signer_component=group,
                            partition=partitions[i] if partitions else ("val" if group == "c04" else "train"), performer_sha256=None,
                            continuous=dict(status="converted", state_key=f"states/s{i}.npz", state_sha256=digest,
                                            available_channels=["body", "head_rotation", "face"], seconds=len(s.timestamps) / 24.)))
    manifest = build_corpus_manifest(corpus_id="t", inputs={"x": "b" * 64}, records=records, split={})
    payload = canonical_json(manifest)
    (root / "manifest.json").write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def tokenizer_args(tmp_path, digest, run, *extra):
    return ["--store", f"dir:{tmp_path / 'store'}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
            "--batch-size", "2", "--warmup", "1", "--checkpoint-every", "2", "--workers", "0",
            "--trained-channels", "body,head_rotation,face", "--architecture", "rvq", "--stage", "tokenizer", "--run", run,
            "--hidden", "16", "--code-dim", "8", "--codebook", "16", "--stages", "2", "--steps", "2", *extra]


def test_release_clean_trains_records_a_release_block_and_chains(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = clean_store(tmp_path / "store")
    trainer = load("train_motion_tokens")
    assert trainer.main(tokenizer_args(tmp_path, digest, "s8c", "--release-clean")) == 0
    run = json.loads((tmp_path / "store/training-runs/s8c/run.json").read_text())
    assert run["release"]["release_clean"] is True and run["release"]["init"] is None
    assert run["release"]["records"] == {f"{C.HOW2SIGN}/train": 3, f"{C.HOW2SIGN}/val": 1}
    key = "training-runs/s8c/checkpoints/step-00000002.pt"
    digest8 = hashlib.sha256((tmp_path / "store" / key).read_bytes()).hexdigest()
    assert trainer.main(tokenizer_args(tmp_path, digest, "d2c", "--release-clean", "--init-key", key,
                                       "--init-sha256", digest8, "--velocity-weight", "head_rotation=0.3")) == 0
    run2 = json.loads((tmp_path / "store/training-runs/d2c/run.json").read_text())
    assert run2["release"]["init"]["run"] == "s8c"
    # a plain run writes no release block (earlier runs' run.json unchanged)
    assert trainer.main(tokenizer_args(tmp_path, digest, "plain")) == 0
    assert "release" not in json.loads((tmp_path / "store/training-runs/plain/run.json").read_text())
    # a release-clean run may not start from a run that is not release-clean
    key_p = "training-runs/plain/checkpoints/step-00000002.pt"
    digest_p = hashlib.sha256((tmp_path / "store" / key_p).read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="not a release-clean run"):
        trainer.main(tokenizer_args(tmp_path, digest, "bad", "--release-clean", "--init-key", key_p, "--init-sha256", digest_p))
    # stage 2 extended --release-clean to the prior stage (tests/test_clean_s2_prior.py); a prior without a
    # release-clean tokenizer is still refused, and the plan-prior stage stays refused
    with pytest.raises(SystemExit, match="needs --tokenizer-key"):
        trainer.main(tokenizer_args(tmp_path, digest, "pri", "--release-clean", "--stage", "prior"))
    with pytest.raises(SystemExit):
        trainer.main(tokenizer_args(tmp_path, digest, "pri", "--release-clean", "--stage", "plan-prior"))


@pytest.mark.parametrize("corpus,groups,partitions,match", [
    ("youtube-asl-v1", ("c02", "c02", "c02", "c04"), None, "not release-clean"),
    ("wlasl-text-r6", ("c02", "c02", "c02", "c04"), None, "not release-clean"),
    (C.HOW2SIGN, ("c02", "c01", "c02", "c04"), None, "signer group"),
    (C.HOW2SIGN, ("c02", "c02", "c04", "c04"), ("train", "train", "train", "val"), "signer group"),   # c04 in train
    (C.HOW2SIGN, ("c02", "c02", "c02", "c02"), ("train", "train", "train", "val"), "signer group"),   # c02 in val
    (C.HOW2SIGN, ("c02", "c02", "c02", "c03"), ("train", "train", "train", "val"), "signer group"),   # c03 in val
    ("asllvd-text-v1", (None,) * 4, ("train", "train", "train", "val"), "outside train"),           # the check's words
    ("youtube-asl-v1", (None,) * 4, ("train",) * 4, "'corpus'"),                                    # the corpus itself
    ("semlex-text-v2", ("c02",) * 4, ("train",) * 4, "'corpus'"),
])
def test_release_clean_refuses_foreign_records(tmp_path, monkeypatch, corpus, groups, partitions, match):
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = clean_store(tmp_path / "store", corpus=corpus, groups=groups, partitions=partitions)
    trainer = load("train_motion_tokens")
    with pytest.raises(SystemExit, match=match):
        trainer.main(tokenizer_args(tmp_path, digest, "x", "--release-clean"))


# ---- the stop/go rule ---------------------------------------------------------------------------------------------------

CHANNELS = ["body", "left_hand", "right_hand", "face", "blink", "head_rotation"]


def synthetic_read(n=240, asllvd=411, rit=141, shift=0., sd=.05, bleu_hyps=None, asllvd_drop=0, rit_drop=0,
                   ratio=1.1, word_ratio=1.1, rit_ratio=1.0, seed=1):
    """A read where everything passes unless told otherwise. ``shift``: what the clean arm loses (nats, mean over clips);
    ``*_drop``: how many of that corpus's d2-correct words the clean arm gets wrong (negative: how many it gains)."""
    rng = np.random.default_rng(seed)
    blank = rng.normal(4., .3, n)
    real = blank - .30 + rng.normal(0, .1, n)
    d2 = blank - .19 + rng.normal(0, .1, n)
    clean = d2 + shift + rng.normal(0, sd, n)
    clean = clean - (np.mean(clean - d2) - shift)                     # exactly: mean(margin_clean - margin_d2) = -shift
    refs = [f"the cat sat on the mat number {i}" for i in range(n)]
    hyps = {"real": refs, "blank": ["the"] * n, "rt_d2": refs, "rt_clean": bleu_hyps or refs}
    corpora = ["asllvd-text-v1"] * asllvd + ["rit-text-r6"] * rit
    y5_d2 = np.zeros(asllvd + rit, bool)
    y5_d2[: int(.7 * asllvd)] = True
    y5_d2[asllvd: asllvd + int(.5 * rit)] = True
    y5_clean = y5_d2.copy()
    for lo, hi, k in ((0, asllvd, asllvd_drop), (asllvd, asllvd + rit, rit_drop)):
        if k > 0:
            y5_clean[np.flatnonzero(y5_d2[lo:hi])[:k] + lo] = False
        elif k < 0:
            y5_clean[np.flatnonzero(~y5_d2[lo:hi])[:-k] + lo] = True
    return dict(
        declared_read=True, pins={k: True for k in K.PINS},
        canary={f: dict(reproduced=True) for f in ("real", "blank", "rt_d2")},
        sentences=dict(signs=[f"s{i}" for i in range(n)], groups=["c01", "c03", "c05"] * (n // 3) + ["c01"] * (n % 3),
                       references=refs, hypotheses=hyps,
                       nll=dict(real=real.tolist(), blank=blank.tolist(), rt_d2=d2.tolist(), rt_clean=clean.tolist())),
        words=dict(labels=["X"] * len(corpora), corpora=corpora, top1={f: [False] * len(corpora) for f in K.WORD_FORMS},
                   top5=dict(real=[True] * len(corpora), rt_d2=y5_d2.tolist(), rt_clean=y5_clean.tolist())),
        channels=dict(rt_d2={c: 1. for c in CHANNELS}, rt_clean={c: (ratio if c == "face" else 1.) for c in CHANNELS}),
        channels_words={"asllvd-text-v1": dict(rt_d2={c: 2. for c in CHANNELS},
                                               rt_clean={c: (2 * word_ratio if c == "blink" else 2.) for c in CHANNELS}),
                        "rit-text-r6": dict(rt_d2={c: 3. for c in CHANNELS}, rt_clean={c: 3. * rit_ratio for c in CHANNELS})})


def test_go_when_everything_holds():
    v = K.decide(synthetic_read())
    assert v["outcome"] == "GO" and not v["void"] and all(c["passed"] for c in v["conditions"].values())
    assert abs(v["conditions"]["primary_likelihood"]["value"]["mean"]) < 1e-9
    assert set(v["conditions"]) == {"primary_likelihood", "bleu", "words_top5", "channels_sentences", "channels_words"}
    assert v["report_only"]["per_group"]["v1-trained (c01+c05)"]["n"] == 160
    assert v["report_only"]["domain_ratios"]["rt_d2"]["body"] == 2. and v["report_only"]["domain_ratios"]["rt_clean"]["blink"] == 2.2


def test_each_condition_alone_stops():
    assert K.decide(synthetic_read(shift=.03))["outcome"] == "STOP"                       # clean loses 0.03 nats
    bad_hyps = [f"completely different words {i}" for i in range(240)]
    v = K.decide(synthetic_read(bleu_hyps=bad_hyps))
    assert v["outcome"] == "STOP" and not v["conditions"]["bleu"]["passed"]
    v = K.decide(synthetic_read(asllvd_drop=30, rit_drop=0))                              # 0.073 on ASLLVD, 0.054 pooled
    assert v["outcome"] == "STOP" and not v["conditions"]["words_top5"]["passed"]
    v = K.decide(synthetic_read(ratio=1.41))
    assert v["outcome"] == "STOP" and not v["conditions"]["channels_sentences"]["passed"]
    v = K.decide(synthetic_read(word_ratio=1.41))
    assert v["outcome"] == "STOP" and not v["conditions"]["channels_words"]["passed"]


def smoke(read):
    read["declared_read"] = False
    return read


def test_rit_cannot_hide_an_asllvd_channel_loss():
    v = K.decide(synthetic_read(word_ratio=1.5, rit_ratio=.5))             # ASLLVD blink 1.5x, RIT much better
    assert v["outcome"] == "STOP" and not v["conditions"]["channels_words"]["passed"]
    assert K.decide(synthetic_read(rit_ratio=2.))["outcome"] == "GO"        # RIT channels are report only
    assert v["report_only"]["channel_ratios_by_word_corpus"]["rit-text-r6"]["blink"] == .5


def test_an_asllvd_loss_cannot_hide_behind_rit_gains():
    v = K.decide(synthetic_read(asllvd_drop=29, rit_drop=-16))       # ASLLVD -0.071, RIT +0.113: pooled -0.024
    w = v["conditions"]["words_top5"]["value"]
    assert w["all"]["mean"] > K.WORD_MARGIN and w["asllvd"]["mean"] < K.WORD_MARGIN
    assert v["outcome"] == "STOP"
    v = K.decide(synthetic_read(asllvd_drop=0, rit_drop=40))          # RIT alone -0.28 (pooled -0.072): the pooled guard
    assert v["outcome"] == "STOP" and v["conditions"]["words_top5"]["value"]["asllvd"]["mean"] == 0


def test_boundaries_are_as_declared():
    assert K.decide(synthetic_read(ratio=1.4))["conditions"]["channels_sentences"]["passed"]         # <= 1.4 passes
    assert K.decide(synthetic_read(word_ratio=1.4))["conditions"]["channels_words"]["passed"]
    # exactly -0.05 on ASLLVD passes (400 words: 20 lost); a smoke-sized read, as the declared counts are 411 / 141
    assert K.decide(smoke(synthetic_read(asllvd=400, rit=160, asllvd_drop=20)), smoke=True)["conditions"]["words_top5"]["passed"]
    assert not K.decide(smoke(synthetic_read(asllvd=400, rit=160, asllvd_drop=21)), smoke=True)["conditions"]["words_top5"]["passed"]
    # the primary needs both lower bounds strictly above the margin
    read = synthetic_read(sd=0.)
    d = np.asarray(read["sentences"]["nll"]["rt_d2"])
    read["sentences"]["nll"]["rt_clean"] = (d - K.MARGIN_NATS + 1e-4).tolist()
    assert not K.decide(read)["conditions"]["primary_likelihood"]["passed"]
    read["sentences"]["nll"]["rt_clean"] = (d - K.MARGIN_NATS - 1e-4).tolist()
    assert K.decide(read)["conditions"]["primary_likelihood"]["passed"]


def test_noisy_primary_fails_on_its_bound_not_its_mean():
    v = K.decide(synthetic_read(shift=.005, sd=.4))
    p = v["conditions"]["primary_likelihood"]
    assert p["value"]["mean"] > K.MARGIN_NATS and not p["passed"] and v["outcome"] == "STOP"


def test_void_conditions():
    for mutate, why in [
        (lambda r: r["canary"]["rt_d2"].update(reproduced=False), "canary"),
        (lambda r: r["canary"].pop("blank"), "canary incomplete"),
        (lambda r: r["pins"].update(clean_is_best=False), "pin clean_is_best"),
        (lambda r: r["pins"].pop("clean_release_clean"), "pin clean_release_clean"),
        (lambda r: r["pins"].update(recognizer_pinned=False), "pin recognizer_pinned"),
        (lambda r: r["pins"].update(clean_args_as_declared=False), "pin clean_args_as_declared"),
        (lambda r: r["pins"].update(clean_init_is_parent_best=False), "pin clean_init_is_parent_best"),
        (lambda r: r["words"].update(labels=["X"] * 499), "word clips"),
        (lambda r: r["channels"]["rt_clean"].pop("face"), "channel face missing"),
        (lambda r: r["channels_words"]["asllvd-text-v1"]["rt_d2"].pop("blink"), "channel blink missing"),
        (lambda r: r["channels"]["rt_d2"].update(face=0.), "channel face"),
        (lambda r: r["channels_words"]["asllvd-text-v1"]["rt_clean"].update(body=float("nan")), "channel body"),
        (lambda r: r.pop("channels_words"), "malformed"),
        (lambda r: r["channels"]["rt_clean"].update(face=None), "malformed"),
        (lambda r: r["words"]["top5"]["rt_clean"].pop(), "different lengths"),
        (lambda r: r["words"].update(corpora=["asllvd-text-v1"] * 552), "per corpus"),
        (lambda r: r["sentences"]["hypotheses"]["rt_clean"].pop(), "sentence fields"),
        (lambda r: r["sentences"]["nll"]["rt_clean"].__setitem__(3, float("nan")), "non-finite"),
        (lambda r: r["sentences"]["nll"]["blank"].pop(), "non-finite or missing"),
    ]:
        read = synthetic_read()
        mutate(read)
        v = K.decide(read)
        assert v["outcome"] == "VOID" and any(why in x for x in v["void"]), why
        assert v["direction_only"] is False
    assert K.decide(synthetic_read(n=239))["outcome"] == "VOID"
    flat = synthetic_read()
    flat["sentences"]["nll"]["real"] = flat["sentences"]["nll"]["blank"]
    assert K.decide(flat)["outcome"] == "VOID"
    both = synthetic_read(shift=-.005, sd=.6)                 # direction only, but void: never flagged
    both["pins"]["clean_is_best"] = False
    assert K.decide(both)["direction_only"] is False


def test_smoke_reads_are_never_verdicts():
    read = synthetic_read()
    read["declared_read"] = False
    with pytest.raises(SystemExit, match="smoke"):
        K.decide(read)
    assert K.decide(read, smoke=True)["declared_read"] is False


def test_direction_only_is_reported_but_not_go():
    v = K.decide(synthetic_read(shift=-.005, sd=.6))
    assert v["outcome"] == "STOP" and v["direction_only"] is True


def test_statistics():
    d = np.array([.1, -.2, .3, .05, 0., -.1])
    b = K.mean_bounds(d, boot=4000)
    assert b["mean"] == pytest.approx(d.mean()) and b["sd"] == pytest.approx(d.std(ddof=1))
    assert b["t"][0] < b["mean"] < b["t"][1] and b["bootstrap"][0] < b["mean"] < b["bootstrap"][1]
    scipy = pytest.importorskip("scipy.stats")
    assert K.t_quantile_975(239) == pytest.approx(scipy.t.ppf(.975, 239))
    refs = ["a b c d e f", "g h i j k l"]
    out = K.bleu_difference(["a b c d e f", "g h i j k l"], ["a b c x y z", "q r s t u v"], refs, boot=200)
    assert out["difference"] > 0 and out["a"] > out["b"]
    with pytest.raises(ValueError):
        K.mean_bounds([1.])
    c = K.canary([1., 2.], ["a", "b"], [1., 2.0005], ["a", "b"])
    assert c["reproduced"] and not K.canary([1., 2.], ["a", "b"], [1., 2.01], ["a", "b"])["reproduced"]
    assert not K.canary([1., 2.], ["a", "c"], [1., 2.], ["a", "b"])["reproduced"]          # 50% identical


def test_the_rule_constants_are_the_declared_ones():
    assert (K.MARGIN_NATS, K.BLEU_MARGIN, K.WORD_MARGIN, K.CHANNEL_RATIO) == (-.024, -.50, -.05, 1.4)
    assert K.WORD_COUNTS == {"asllvd-text-v1": 411, "rit-text-r6": 141}
    assert (K.BOOT, K.SEED, K.MIN_WORDS, K.D20_FREE_CLIPS) == (10_000, 0, 500, 240)
    assert K.CLEAN_MIX[1] == "22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd"
    assert set(K.PINS) == {"clean_config_is_d2s", "clean_parent_config_is_s8s", "clean_is_best", "clean_release_clean",
                           "clean_manifest", "recognizer_pinned", "clean_args_as_declared", "clean_init_is_parent_best"}
    assert (K.S8C_ARGS["steps"], K.S8C_ARGS["lr"], K.S8C_ARGS["warmup"], K.S8C_ARGS["patience"]) == (40000, 3e-4, 1000, 5)
    assert (K.D2C_ARGS["steps"], K.D2C_ARGS["lr"], K.D2C_ARGS["warmup"], K.D2C_ARGS["patience"]) == (60000, 1.5e-4, 500, 10)
    assert K.D2C_ARGS["corpus_weight"] == ["how2sign-two-view-text-v1=2"] and K.D2C_ARGS["codebook_follows_lr"] is True
    assert K.S8C_ARGS["velocity_weight"] == [] and K.S8C_ARGS["codebook_follows_lr"] is False


def test_args_as_declared_names_every_difference():
    recorded = dict(K.D2C_ARGS)
    assert K.args_as_declared(recorded, K.D2C_ARGS, smoke=False) == []
    recorded.update(lr=3e-4, steps=200)
    assert K.args_as_declared(recorded, K.D2C_ARGS, smoke=False) == ["lr", "steps"]
    assert K.args_as_declared(recorded, K.D2C_ARGS, smoke=True) == ["lr"]       # a smoke may only change step counts
    assert K.args_as_declared({}, K.S8C_ARGS, smoke=False) == sorted(k for k in K.S8C_ARGS if K.S8C_ARGS[k] is not None)


def test_the_job_passes_the_declared_arguments():
    """The pod job's trainer flags are the declared ones (the read's pins check the recorded run.json again)."""
    job = (ROOT / "runpod/fleet/clean_tok_s1.sh").read_text()
    for flag in ("--lr 3e-4 --warmup 1000", "--patience 5", "--lr 1.5e-4 --warmup 500", "--patience 10", "--codebook-follows-lr",
                 "--velocity-weight head_rotation=0.3", "--velocity-weight head_translation=0.3",
                 "--corpus-weight how2sign-two-view-text-v1=2", "--batch-size 64", "--val-batches 32", "--stages 8",
                 "--codebook 512", "--hidden 512", "--code-dim 128", "--down-layers 0", "--base-blocks 4", "--release-clean",
                 "S8_STEPS=40000 D2_STEPS=60000 EVERY=1000", K.CLEAN_MIX[1]):
        assert flag in job, flag


def test_every_helper_the_read_calls_exists():
    """A missing attribute (the review found tok_v1.load_reader) would crash the pod read: check every ``X.name``."""
    import re
    import s2_lib as L
    import tok_probes as P
    import tok_v1 as T1
    source = (ROOT / "scripts/clean_tok_check.py").read_text()
    for alias, module in (("L", L), ("P", P), ("T1", T1)):
        for name in set(re.findall(rf"\b{alias}\.([A-Za-z_][A-Za-z0-9_]*)", source)):
            assert hasattr(module, name), f"{alias}.{name}"


def test_primary_needs_both_bounds_strictly_above_the_margin():
    m = K.MARGIN_NATS
    assert K.primary_passed(dict(bootstrap=[m + 1e-9, 0.], t=[m + 1e-9, 0.]))
    assert not K.primary_passed(dict(bootstrap=[m, 0.], t=[m + .01, 0.]))
    assert not K.primary_passed(dict(bootstrap=[m + .01, 0.], t=[m, 0.]))
    assert not K.primary_passed(dict(bootstrap=[m - .01, 0.], t=[m + .01, 0.]))
    assert not K.primary_passed(dict(bootstrap=[m + .01, 0.], t=[m - .01, 0.]))


def test_bleu_guard_boundary_and_direction_flag(monkeypatch):
    for diff, ok in ((-.5, True), (-.5000001, False)):
        monkeypatch.setattr(K, "bleu_difference", lambda *a, d=diff, **k: dict(a=1., b=1. - d, difference=d, ci95=[d - 1, d + 1]))
        assert K.decide(synthetic_read())["conditions"]["bleu"]["passed"] is ok
    monkeypatch.undo()
    assert K.decide(synthetic_read(shift=.03))["direction_only"] is False       # a clear loss is never "direction only"


def test_release_clean_init_must_share_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = clean_store(tmp_path / "store")
    trainer = load("train_motion_tokens")
    assert trainer.main(tokenizer_args(tmp_path, digest, "s8c", "--release-clean")) == 0
    key = "training-runs/s8c/checkpoints/step-00000002.pt"
    digest8 = hashlib.sha256((tmp_path / "store" / key).read_bytes()).hexdigest()
    other = json.loads((tmp_path / "store/manifest.json").read_text())
    other["corpus_id"] = "t2"
    payload = canonical_json(other)
    (tmp_path / "store/manifest.json").write_bytes(payload)              # the same records, another manifest
    with pytest.raises(SystemExit, match="not a release-clean run on this manifest"):
        trainer.main(tokenizer_args(tmp_path, hashlib.sha256(payload).hexdigest(), "d2c", "--release-clean",
                                    "--init-key", key, "--init-sha256", digest8))


def test_the_verdict_needs_the_reads_own_code(tmp_path):
    from signtranslator.eval import provenance
    read = synthetic_read()
    read["code_digest"] = "0" * 64
    (tmp_path / "read.json").write_text(json.dumps(read))
    with pytest.raises(SystemExit, match="refused"):
        K.main(["verdict", "--store", f"dir:{tmp_path}", "--read-file", str(tmp_path / "read.json")])
    read["code_digest"] = provenance.code_digest(extra_files=(K.JOB_FILE, K.RULE_FILE))
    (tmp_path / "read.json").write_text(json.dumps(read))
    assert K.main(["verdict", "--store", f"dir:{tmp_path}", "--read-file", str(tmp_path / "read.json"),
                   "--output-key", "v.json"]) == 0
    verdict = json.loads((tmp_path / "v.json").read_text())
    assert verdict["outcome"] == "GO" and verdict["code_digest"] == read["code_digest"]
    with pytest.raises(SystemExit, match="write-once"):
        K.main(["verdict", "--store", f"dir:{tmp_path}", "--read-file", str(tmp_path / "read.json"), "--output-key", "v.json"])
