"""Clean retrain stage 2 (docs/research/clean_retrain_stage2_plan.md 5.1 items 1-3): the clean prior mix builder's
leak checks, the trainer's ``--release-clean`` for the prior stage, and ``--schedule-steps``; adversarial cases for
each refusal."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data_engineering import clean_sources as C  # noqa: E402
from tests.test_clean_tok_s1 import (ASLLVD_PREFIX, H2S_PREFIX, PLAN_PREFIX, RIT_PREFIX, clean_store, load, rec,  # noqa: E402
                                     sha, tokenizer_args)

P = load("build_clean_prior_mix")


# ---- the builder ----------------------------------------------------------------------------------------------------

def r10():
    yt = "acquisition/2026-10-17-v1/youtube-asl-v1/states/"
    return dict(corpus_id="round10-mixed-v1", records=[
        rec("h-a", C.HOW2SIGN, "train", H2S_PREFIX, "c02"), rec("h-b", C.HOW2SIGN, "train", H2S_PREFIX, "c02"),
        rec("h-c", C.HOW2SIGN, "train", H2S_PREFIX, "c04"), rec("h-d", C.HOW2SIGN, "val", H2S_PREFIX, "c03"),
        rec("h-e", C.HOW2SIGN, "test", H2S_PREFIX, "c00"), rec("h-f", C.HOW2SIGN, "val", H2S_PREFIX, "c01"),
        rec("h-g", C.HOW2SIGN, "heldout_official", H2S_PREFIX),
        rec("v-a", "asllvd-text-v1", "train", ASLLVD_PREFIX), rec("v-b", "asllvd-text-v1", "val", ASLLVD_PREFIX),
        rec("v-c", "asllvd-text-v1", "test", ASLLVD_PREFIX),
        rec("p-a", "asllrp-dai2-plan-v2", "train", PLAN_PREFIX), rec("p-b", "asllrp-dai2-plan-v2", "val", PLAN_PREFIX),
        rec("r-a", "rit-text-r6", "train", RIT_PREFIX), rec("r-b", "rit-text-r6", "val", RIT_PREFIX),
        rec("w-a", "wlasl-text-r6", "train", "acquisition/2026-10-17-v1/derived/wlasl-v0.3/states/"),
        rec("y-a", "youtube-asl-v1", "train", yt), rec("y-b", "youtube-asl-v1", "monitor", yt)])


def r3c():
    return dict(corpus_id="round3c-mixed-v1", records=[
        rec("v-u", "asllvd-text-v1", "val", ASLLVD_PREFIX), rec("y-c", "youtube-asl-v1", "train", "x/yt/")])


def build(src=None, r3=None, extra=(), free=("h-d",), val_c04=False):
    src, r3 = src or r10(), r3 or r3c()
    return P.build_manifest(src, r3, "a" * 64, [r3, src, *extra], dict(records=[dict(sign=s) for s in free]), None,
                            val_c04)


def test_default_mix_is_the_clean_train_core_without_val():
    manifest, provenance = build()
    got = {(r["sign"], r["partition"]) for r in manifest["records"]}
    assert got == {("h-a", "train"), ("h-b", "train"), ("v-a", "train"), ("p-a", "train"), ("r-a", "train")}
    assert provenance["totals"]["val"]["records"] == 0 and provenance["leak_check"]["failures"] == 0
    assert manifest["corpus_id"] == "clean-prior-core-v1" and "How2Sign" in manifest["license"]
    assert provenance["matches_plan_counts"] is False       # toy counts are not the plan's


def test_val_c04_is_the_disclosed_fallback_only():
    manifest, provenance = build(val_c04=True)
    assert ("h-c", "val") in {(r["sign"], r["partition"]) for r in manifest["records"]}
    assert provenance["val_c04"] is True


def test_target_partition_never_keeps_eval_or_never_signers():
    t = P.target_partition
    for group in ("c00", "c01", "c03", "c05", None):
        assert t(dict(corpus=C.HOW2SIGN, partition="train", signer_component=group), True) is None
    assert t(dict(corpus=C.HOW2SIGN, partition="train", signer_component="c04")) is None
    assert t(dict(corpus=C.HOW2SIGN, partition="val", signer_component="c04"), True) is None   # val records never
    for corpus in ("asllvd-text-v1", "rit-text-r6", "asllrp-dai2-plan-v2"):
        for p in ("val", "test", "heldout_official", "monitor"):
            assert t(dict(corpus=corpus, partition=p)) is None
        assert t(dict(corpus=corpus, partition="train")) == "train"
    for corpus in ("youtube-asl-v1", "wlasl-text-r6", "semlex-text-v2"):
        assert t(dict(corpus=corpus, partition="train")) is None


@pytest.mark.parametrize("field", ["state_sha256", "state_key"])
def test_a_non_clean_state_under_a_clean_name_is_refused(field):
    src = r10()
    yt = next(r for r in src["records"] if r["sign"] == "y-a")
    next(r for r in src["records"] if r["sign"] == "v-a")["continuous"][field] = yt["continuous"][field]
    with pytest.raises(SystemExit, match="non_clean_content"):
        build(src)


def test_a_state_of_another_non_clean_manifest_is_refused():
    other = dict(corpus_id="semlex-text-v2", records=[dict(sign="s-a", partition="train", continuous=dict(
        state_key="x/s.npz", state_sha256=sha("stater-a")))])
    with pytest.raises(SystemExit, match="non_clean_content"):
        build(extra=[other])


def test_an_r3c_evaluation_state_reused_in_training_is_refused():
    r3 = r3c()
    r3["records"][0]["continuous"]["state_sha256"] = sha("statev-a")     # r3c's ASLLVD val clip = r10's train clip
    with pytest.raises(SystemExit, match="evaluation_content"):
        build(r3=r3)


def test_an_r10_evaluation_state_reused_is_refused():
    src = r10()
    next(r for r in src["records"] if r["sign"] == "p-b")["continuous"]["state_key"] = \
        next(r for r in src["records"] if r["sign"] == "p-a")["continuous"]["state_key"]
    with pytest.raises(SystemExit, match="evaluation_content"):
        build(src)


def test_d20_free_clip_is_refused():
    with pytest.raises(SystemExit, match="d20_free"):
        build(free=("h-a",))


def leak(records, src=None, val_c04=False):
    src = src or r10()
    T = P.T
    return P.leak_check(records, src, T.non_clean_index([src])[:2], P.eval_index([src]), set(), val_c04)


def test_leak_check_refuses_each_class():
    src = r10()
    good = P.select(src)
    assert leak(good, src)["failures"] == 0
    by = {r["sign"]: r for r in src["records"]}
    cases = {
        "corpus": lambda rs: rs.append(dict(by["w-a"])),
        "signer": lambda rs: rs.append(dict(by["h-f"], partition="train")),
        "partition": lambda rs: rs.append(dict(by["v-b"])),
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


def test_c04_val_is_refused_without_the_flag_and_a_val_source_record_is_not_a_source():
    src = r10()
    records = P.select(src, val_c04=True)
    with pytest.raises(SystemExit, match="signer"):
        leak(records, src, val_c04=False)
    assert leak(records, src, val_c04=True)["failures"] == 0
    # a record copied from an evaluation partition, relabelled train, is not a train source record
    bad = copy.deepcopy(P.select(src)) + [dict(next(r for r in src["records"] if r["sign"] == "r-b"), partition="train")]
    with pytest.raises(SystemExit, match="not_source_record"):
        leak(bad, src)


# ---- the trainer: --release-clean for the prior stage and --schedule-steps --------------------------------------------

PRIOR = ["--d-model", "16", "--heads", "2", "--text-layers", "1", "--token-layers", "1", "--feedforward", "32",
         "--depth-layers", "1"]


def prior_args(tmp_path, digest, run, tok_key, tok_sha, tok_manifest, *extra):
    args = tokenizer_args(tmp_path, digest, run, "--stage", "prior", "--tokenizer-key", tok_key, "--tokenizer-sha256",
                          tok_sha, *PRIOR, *extra)
    return args + (["--tokenizer-manifest-sha256", tok_manifest] if tok_manifest else [])


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = clean_store(tmp_path / "store")
    trainer = load("train_motion_tokens")
    assert trainer.main(tokenizer_args(tmp_path, digest, "tokc", "--release-clean")) == 0
    assert trainer.main(tokenizer_args(tmp_path, digest, "tokp")) == 0                       # not release-clean
    keys = {}
    for run in ("tokc", "tokp"):
        key = f"training-runs/{run}/checkpoints/step-00000002.pt"
        keys[run] = (key, hashlib.sha256((tmp_path / "store" / key).read_bytes()).hexdigest())
    return tmp_path, digest, trainer, keys


def test_release_clean_prior_trains_and_records_the_tokenizer(world):
    tmp_path, digest, trainer, keys = world
    key, tsha = keys["tokc"]
    assert trainer.main(prior_args(tmp_path, digest, "p0", key, tsha, digest, "--release-clean")) == 0
    run = json.loads((tmp_path / "store/training-runs/p0/run.json").read_text())
    assert run["release"]["release_clean"] is True
    assert run["release"]["tokenizer"] == dict(key=key, sha256=tsha, run="tokc", manifest_sha256=digest, listed=False)
    # the F12 leg: warm start from the clean prior's checkpoint, same tokenizer
    pkey = "training-runs/p0/checkpoints/step-00000002.pt"
    psha = hashlib.sha256((tmp_path / "store" / pkey).read_bytes()).hexdigest()
    assert trainer.main(prior_args(tmp_path, digest, "p0b", key, tsha, digest, "--release-clean", "--init-key", pkey,
                                   "--init-sha256", psha)) == 0
    assert json.loads((tmp_path / "store/training-runs/p0b/run.json").read_text())["release"]["init"]["run"] == "p0"
    # a plain prior writes no release block, and a clean prior may not start from it
    assert trainer.main(prior_args(tmp_path, digest, "pp", key, tsha, digest)) == 0
    assert "release" not in json.loads((tmp_path / "store/training-runs/pp/run.json").read_text())
    ppk = "training-runs/pp/checkpoints/step-00000002.pt"
    ppsha = hashlib.sha256((tmp_path / "store" / ppk).read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="not a release-clean run"):
        trainer.main(prior_args(tmp_path, digest, "bad", key, tsha, digest, "--release-clean", "--init-key", ppk,
                                "--init-sha256", ppsha))


def test_release_clean_prior_refuses_a_non_clean_tokenizer(world):
    tmp_path, digest, trainer, keys = world
    key, tsha = keys["tokp"]
    with pytest.raises(SystemExit, match="not a checkpoint of a release-clean tokenizer"):
        trainer.main(prior_args(tmp_path, digest, "x", key, tsha, digest, "--release-clean"))


def test_release_clean_prior_refuses_a_missing_or_wrong_tokenizer_manifest(world):
    tmp_path, digest, trainer, keys = world
    key, tsha = keys["tokc"]
    with pytest.raises(SystemExit, match="--tokenizer-manifest-sha256"):
        trainer.main(prior_args(tmp_path, digest, "x", key, tsha, None, "--release-clean"))
    with pytest.raises(SystemExit, match="not a checkpoint of a release-clean tokenizer"):
        trainer.main(prior_args(tmp_path, digest, "x", key, tsha, "c" * 64, "--release-clean"))


@pytest.mark.parametrize("flag,value", [("--text-model", "bert-base-uncased"), ("--plan-tokenizer-key", "training-runs/a/checkpoints/b.pt"),
                                        ("--init-text-key", "training-runs/a/checkpoints/b.pt")])
def test_release_clean_prior_refuses_non_clean_side_models(world, flag, value):
    tmp_path, digest, trainer, keys = world
    key, tsha = keys["tokc"]
    extra = [flag, value] + (["--plan-tokenizer-sha256", "d" * 64] if flag == "--plan-tokenizer-key" else []) + \
        (["--stage", "plan-prior"] if flag == "--init-text-key" else [])
    with pytest.raises(SystemExit):
        trainer.main(prior_args(tmp_path, digest, "x", key, tsha, digest, "--release-clean", *extra))


def test_release_clean_prior_refuses_a_key_outside_a_run(world):
    tmp_path, digest, trainer, keys = world
    with pytest.raises(SystemExit, match="training-runs/<run>/checkpoints"):
        trainer.main(prior_args(tmp_path, digest, "x", "somewhere/tok.pt", keys["tokc"][1], digest, "--release-clean"))


def test_require_listed_tokenizer(world, monkeypatch):
    tmp_path, digest, trainer, keys = world
    key, tsha = keys["tokc"]
    with pytest.raises(SystemExit, match="not in RELEASE_CLEAN_TOKENIZERS"):
        trainer.main(prior_args(tmp_path, digest, "x", key, tsha, digest, "--release-clean", "--require-listed-tokenizer"))
    import signtranslator.generation.recognizer_corpora as rc
    monkeypatch.setattr(rc, "RELEASE_CLEAN_TOKENIZERS", frozenset({key}))
    monkeypatch.setattr(rc, "RELEASE_CLEAN_TOKENIZER_SHA256", {key: "f" * 64})          # listed key, other bytes: refused
    with pytest.raises(SystemExit, match="not in RELEASE_CLEAN_TOKENIZERS"):
        trainer.main(prior_args(tmp_path, digest, "x2", key, tsha, digest, "--release-clean", "--require-listed-tokenizer"))
    monkeypatch.setattr(rc, "RELEASE_CLEAN_TOKENIZER_SHA256", {key: tsha})
    assert trainer.main(prior_args(tmp_path, digest, "ok", key, tsha, digest, "--release-clean",
                                   "--require-listed-tokenizer")) == 0
    with pytest.raises(SystemExit, match="is for --release-clean --stage prior"):
        trainer.main(tokenizer_args(tmp_path, digest, "y", "--require-listed-tokenizer"))


def test_release_clean_prior_refuses_an_init_over_another_tokenizer(world):
    """A clean prior run over tokenizer A may not warm-start a clean run over tokenizer B (same config)."""
    tmp_path, digest, trainer, keys = world
    assert trainer.main(tokenizer_args(tmp_path, digest, "tokc2", "--release-clean", "--seed", "3")) == 0
    key2 = "training-runs/tokc2/checkpoints/step-00000002.pt"
    sha2 = hashlib.sha256((tmp_path / "store" / key2).read_bytes()).hexdigest()
    key, tsha = keys["tokc"]
    assert sha2 != tsha
    assert trainer.main(prior_args(tmp_path, digest, "pa", key, tsha, digest, "--release-clean")) == 0
    pkey = "training-runs/pa/checkpoints/step-00000002.pt"
    psha = hashlib.sha256((tmp_path / "store" / pkey).read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="another tokenizer"):
        trainer.main(prior_args(tmp_path, digest, "pb", key2, sha2, digest, "--release-clean", "--init-key", pkey,
                                "--init-sha256", psha))


def test_plan_prior_stage_stays_refused(world):
    tmp_path, digest, trainer, keys = world
    with pytest.raises(SystemExit):
        trainer.main(prior_args(tmp_path, digest, "x", *keys["tokc"], digest, "--release-clean", "--stage", "plan-prior"))


def test_schedule_steps_sets_the_cosine_length_only(world, monkeypatch):
    tmp_path, digest, trainer, keys = world
    calls = []
    real = trainer.lr_at
    monkeypatch.setattr(trainer, "lr_at", lambda step, **kw: calls.append((step, kw["total"])) or real(step, **kw))
    key, tsha = keys["tokc"]
    assert trainer.main(prior_args(tmp_path, digest, "s1", key, tsha, digest, "--schedule-steps", "60")) == 0
    assert calls == [(0, 60), (1, 60)]
    assert sorted(p.name for p in (tmp_path / "store/training-runs/s1/checkpoints").iterdir()) == ["step-00000002.pt"]
    calls.clear()
    assert trainer.main(prior_args(tmp_path, digest, "s2", key, tsha, digest)) == 0
    assert calls == [(0, 2), (1, 2)]                                 # default: --steps, as every earlier run
    with pytest.raises(SystemExit, match="at least --steps"):
        trainer.main(prior_args(tmp_path, digest, "s3", key, tsha, digest, "--schedule-steps", "1"))


def test_lr_at_a_stopped_schedule_is_not_decayed():
    """L11c's leg: a 60000-step schedule stopped at 20000 ends at 75% of the peak, not at 0."""
    from train_text_to_motion import lr_at
    assert lr_at(19_999, base=3e-4, warmup=1000, total=60_000) == pytest.approx(3e-4 * .5 * (1 + __import__("math").cos(
        __import__("math").pi * 18_999 / 59_000)))
    assert lr_at(19_999, base=3e-4, warmup=1000, total=60_000) > .7 * 3e-4
    assert lr_at(19_999, base=3e-4, warmup=1000, total=20_000) < 1e-9


# ---- the pod script --------------------------------------------------------------------------------------------------

SCRIPT = ROOT / "runpod/fleet/clean_prior_s2.sh"
# W14b's chain's recorded arguments (training-runs/tokens-rvq-d0b-prior-r11-l11c and -r12-f12 run.json, read 2027-01-01)
CHAIN = {"--architecture": "rvq", "--batch-size": "64", "--d-model": "384", "--feedforward": "1536", "--token-layers": "6",
         "--depth-layers": "2", "--text-layers": "4", "--history-dropout": "0.5", "--history-stages": "1", "--fps": "24",
         "--conform-to-corpus": "how2sign-two-view-text-v1", "--lr": "3e-4", "--warmup": "1000", "--val-batches": "32"}
SWITCHES = {"--locus-conditioning", "--part-valid-loss", "--release-clean"}


def dry(**env):
    import os
    import subprocess
    out = subprocess.run(["bash", str(SCRIPT)], env=dict(os.environ, DRY_RUN="1", **env), capture_output=True, text=True)
    return out.returncode, out.stdout.split("\n")[:-1] if out.returncode == 0 else out.stdout + out.stderr


def options(tokens):
    values, weights = {}, []
    for i, t in enumerate(tokens):
        if t.startswith("--") and i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            if t == "--corpus-weight":
                weights.append(tokens[i + 1])
            else:
                values[t] = tokens[i + 1]
    return values, weights, {t for t in tokens if t.startswith("--")}


@pytest.mark.parametrize("leg,env,steps,sched,weight", [
    ("l11c", {}, "20000", "60000", "60"),
    ("f12", {"INIT_SHA": "a" * 64}, "21000", "21000", "3"),
    ("f12", {"INIT_SHA": "a" * 64, "F12_STEPS": "60000"}, "60000", "60000", "3")])
def test_pod_script_is_w14b_chain_recipe_on_the_clean_mix(leg, env, steps, sched, weight):
    code, tokens = dry(LEG=leg, **env)
    assert code == 0, tokens
    values, weights, flags = options(tokens)
    assert {k: values[k] for k in CHAIN} == CHAIN and SWITCHES <= flags
    assert values["--steps"] == steps and values["--schedule-steps"] == sched
    assert sorted(weights) == [f"asllvd-text-v1={weight}", f"rit-text-r6={weight}"]      # no WLASL, no Sem-Lex
    assert "--require-listed-tokenizer" in flags and "--text-model" not in flags
    assert values["--tokenizer-sha256"].startswith("1e0b9e6b") and values["--tokenizer-manifest-sha256"].startswith("22a79baa")
    assert values["--manifest-sha256"].startswith("65484269")
    assert ("--init-key" in flags) == (leg == "f12")


@pytest.mark.parametrize("env,match", [
    ({"LEG": "f12"}, "INIT_SHA"), ({"LEG": "f12", "INIT_SHA": "a" * 64, "F12_STEPS": "30000"}, "21000 or 60000"),
    ({"LEG": "w14b"}, "unknown LEG"), ({"LEG": "l11c", "REQUIRE_LISTED": "0"}, "smoke only")])
def test_pod_script_refusals(env, match):
    code, text = dry(**env)
    assert code != 0 and match in text


def test_pod_script_smoke_may_lift_the_listing_only_in_a_smoke():
    code, tokens = dry(LEG="l11c", SMOKE="1", REQUIRE_LISTED="0")
    assert code == 0 and "--require-listed-tokenizer" not in tokens
    values, _, _ = options(tokens)
    assert values["--steps"] == "300" and values["--run"].endswith("-smoke")


def test_t_c_prime_is_the_one_listed_release_clean_tokenizer():
    import signtranslator.generation.recognizer_corpora as rc
    key = "training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt"
    assert rc.RELEASE_CLEAN_TOKENIZERS == frozenset({key})
    assert rc.RELEASE_CLEAN_TOKENIZER_SHA256[key].startswith("1e0b9e6b")
    assert "training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt" not in rc.RELEASE_CLEAN_TOKENIZERS
    # the pod script's pins are exactly the listed pair
    text = SCRIPT.read_text()
    assert f"TOKKEY={key}" in text and f"TSHA={rc.RELEASE_CLEAN_TOKENIZER_SHA256[key]}" in text
