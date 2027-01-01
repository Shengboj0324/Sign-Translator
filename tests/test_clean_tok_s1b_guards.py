"""Clean retrain stage 1b: the stage-B stability guards (deferred codebook updates, the commitment spike guard, the
codebook write cap) and the health measures. Adversarial: injected spike steps must leave the codebooks, the weights and
the optimizer untouched; the cap must keep a spike's latents out of the codebooks; without the guards the same injection
does reach the codebooks (so the tests can fail)."""
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data.multichannel import collate_multichannel  # noqa: E402
from signtranslator.generation.motion_rvq import MotionRVQ, rvq_loss  # noqa: E402
from tests.test_generation_motion_rvq import small  # noqa: E402
from tests.test_generation_signing_space import signer_state  # noqa: E402
from tests.test_train_text_to_motion_script import store_with_manifest  # noqa: E402


def load_script():
    spec = importlib.util.spec_from_file_location("train_tokens_s1b", ROOT / "scripts/train_motion_tokens.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def books(model) -> dict:
    return {f"{p}.{n}": getattr(model.quantizers[p], n).clone() for p, _ in model.parts for n in ("codes", "code_mass", "code_sum")}


def same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def batch_and_config(amplitude=.4):
    states = [signer_state(s, frames=24, amplitude=amplitude) for s in range(3)]
    return collate_multichannel(states), small(states[0])


# ---- the model level ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("reseed", [True, False])
def test_a_deferred_update_applied_after_the_step_equals_the_immediate_update(reseed):
    batch, config = batch_and_config()
    out = []
    for defer in (False, True):
        torch.manual_seed(0)
        model = MotionRVQ(config).train()
        model.codebook_reseed = reseed
        with torch.no_grad():                       # kill some codes so re-seeding (and its random draws) happens
            model.quantizers["body"].code_mass[0, :5] = 1e-6
        model.defer_codebook_update = defer
        torch.manual_seed(1)
        loss, _ = rvq_loss(model, batch, stages=3)
        if defer:
            assert model.pending_codebook_update is not None
            loss.backward()                         # the trainer applies the update after the backward pass
            assert model.apply_pending_codebook_update() is None
            assert model.pending_codebook_update is None
        out.append((books(model), torch.rand(3)))
    assert same(out[0][0], out[1][0]) and torch.equal(out[0][1], out[1][1])   # same buffers, same random stream


def test_an_infinite_cap_is_the_earlier_update_and_reports_its_statistics():
    batch, config = batch_and_config()
    results = []
    for cap in (None, torch.full((4,), float("inf"))):
        torch.manual_seed(0)
        model = MotionRVQ(config).train()
        model.defer_codebook_update = True
        torch.manual_seed(1)
        rvq_loss(model, batch, stages=3)
        stats = model.apply_pending_codebook_update(cap=None if cap is None else cap[:len(model.parts)])
        results.append((books(model), stats))
    assert same(results[0][0], results[1][0])
    assert results[0][1] is None and results[1][1]["refused"] == [0] * len(results[1][1]["refused"])
    assert all(x > 0 for x in results[1][1]["kept_max"])


def spiked_update(config, batch, *, scale=1e6, cap=None, poison=None):
    """Codebooks after one update whose first example's latents are multiplied by ``scale`` (or set to ``poison``)."""
    from signtranslator.generation.text_to_motion import diffusion_targets
    torch.manual_seed(0)
    model = MotionRVQ(config).train()
    with torch.no_grad():
        latents = model.encode(diffusion_targets(config.motion, batch))
        for v in latents.values():
            v[0] = v[0] * scale if poison is None else torch.full_like(v[0], poison)
        _, codes, inputs = model.quantize(latents)
        stats = model.update_codebooks(inputs, codes, model.token_valid(batch.frame_valid), cap=cap)
    return model, stats


def test_the_cap_keeps_a_spikes_latents_out_of_every_codebook_and_the_uncapped_update_takes_them():
    batch, config = batch_and_config()
    torch.manual_seed(0)
    start = max(float(MotionRVQ(config).quantizers[p].codes.norm(dim=-1).max()) for p in ("body", "left_hand", "right_hand", "face")
                if p in dict(MotionRVQ(config).parts))
    uncapped, _ = spiked_update(config, batch)
    top = max(float(uncapped.quantizers[p].codes.norm(dim=-1).max()) for p, _ in uncapped.parts)
    assert top > 1e3 * max(start, 1.)                                   # the injection does poison an uncapped update
    capped, stats = spiked_update(config, batch, cap=torch.full((len(uncapped.parts),), 50.))
    top_capped = max(float(capped.quantizers[p].codes.norm(dim=-1).max()) for p, _ in capped.parts)
    assert top_capped < 50. and all(r > 0 for r in stats["refused"]) and all(x <= 50. for x in stats["kept_max"])


@pytest.mark.parametrize("poison", [float("inf"), float("nan")])
def test_non_finite_latents_are_refused_and_the_codebooks_stay_finite(poison):
    batch, config = batch_and_config()
    model, stats = spiked_update(config, batch, poison=poison, cap=torch.full((len(MotionRVQ(config).parts),), float("inf")))
    assert all(r > 0 for r in stats["refused"])
    assert all(bool(torch.isfinite(t).all()) for t in books(model).values())


def test_discarding_a_deferred_update_leaves_the_codebooks_byte_identical_and_apply_needs_a_pending_update():
    batch, config = batch_and_config()
    torch.manual_seed(0)
    model = MotionRVQ(config).train()
    model.defer_codebook_update = True
    before = books(model)
    rvq_loss(model, batch, stages=3)
    model.discard_pending_codebook_update()
    assert same(before, books(model))
    with pytest.raises(RuntimeError, match="no pending"):
        model.apply_pending_codebook_update()
    model.eval()
    rvq_loss(model, batch, stages=3)                # evaluation never stores or applies an update
    assert model.pending_codebook_update is None and same(before, books(model))


# ---- the trainer: injected spike steps ----------------------------------------------------------------------------------

SPIKES = (26, 27)          # training forward calls (1-based) whose latents are multiplied by 1e6


def run_with_spikes(tmp_path, monkeypatch, flags, *, steps=30, name="g", spikes=SPIKES, dropout="0", counts=None):
    """Train a tiny tokenizer with spike steps injected; returns (snapshots per training call, log, script).
    ``counts`` (a dict) receives the number of weight-EMA updates and optimizer steps."""
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = store_with_manifest(tmp_path / "store")
    script = load_script()
    real = script.MotionRVQ.encode
    calls, snapshots = [0], {}

    def encode(self, unit):
        if self.training:
            calls[0] += 1
            snapshots[calls[0]] = dict(books=books(self), weights={n: p.detach().clone() for n, p in self.named_parameters()})
        z = real(self, unit)
        if self.training and calls[0] in spikes:
            z = {k: v * 1e6 for k, v in z.items()}
        return z
    monkeypatch.setattr(script.MotionRVQ, "encode", encode)
    if counts is not None:
        counts.update(ema=0, step=0)
        ema_update, adam_step = script.WeightEMA.update, torch.optim.AdamW.step

        def counted_ema(self, model):
            counts["ema"] += 1
            return ema_update(self, model)

        def counted_step(self, *a, **k):
            counts["step"] += 1
            return adam_step(self, *a, **k)
        monkeypatch.setattr(script.WeightEMA, "update", counted_ema)
        monkeypatch.setattr(torch.optim.AdamW, "step", counted_step)
    store = tmp_path / "store"
    assert script.main(["--store", f"dir:{store}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
                        "--batch-size", "2", "--warmup", "1", "--checkpoint-every", "100", "--val-every", "100",
                        "--workers", "0", "--trained-channels", "body,head_rotation,face", "--architecture", "rvq",
                        "--stage", "tokenizer", "--run", name, "--hidden", "16", "--code-dim", "8", "--codebook", "16",
                        "--stages", "2", "--down-layers", "1", "--quantizer-dropout", dropout, "--steps", str(steps)] + flags) == 0
    log = json.loads((store / f"training-runs/{name}/log/step-{steps:08d}.json").read_text())
    return snapshots, log, store


GUARDS = ["--defer-codebook-updates", "--skip-commitment-spikes", "20", "--codebook-write-cap", "10"]
JOB_FLAGS = ["--defer-codebook-updates", "--skip-grad-spikes", "8", "--skip-commitment-spikes", "20",
             "--codebook-write-cap", "10"]                          # the job's exact guard set


@pytest.mark.parametrize("flags", [GUARDS, JOB_FLAGS])
def test_injected_spike_steps_change_no_codebook_no_weight_no_ema_no_optimizer_and_are_counted(tmp_path, monkeypatch, flags):
    counts = {}
    snaps, log, _ = run_with_spikes(tmp_path, monkeypatch, flags, counts=counts)
    for k in SPIKES:                                # the state after a spike step equals the state before it
        assert same(snaps[k]["books"], snaps[k + 1]["books"])
        assert same(snaps[k]["weights"], snaps[k + 1]["weights"])
    assert not same(snaps[SPIKES[0] - 1]["books"], snaps[SPIKES[0]]["books"])    # an ordinary step does move them
    assert counts == dict(ema=30 - len(SPIKES), step=30 - len(SPIKES))          # no EMA update, no optimizer step
    assert log[-1]["skipped_commitment"] == len(SPIKES) and log[-1]["skipped_steps"] == len(SPIKES)
    assert log[-1]["refused_codebook_writes"] == 0
    assert [e["step"] for e in log if e.get("skipped")] == [k for k in SPIKES]


def test_a_skipped_non_finite_step_does_not_stop_the_run(tmp_path, monkeypatch):
    """A guarded skip of a non-finite loss changed nothing, so the finiteness refusal exempts it."""
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = store_with_manifest(tmp_path / "store")
    script = load_script()
    real, calls = script.rvq_loss, iter(range(10 ** 6))

    def poisoned(model, motion, **kw):
        loss, terms = real(model, motion, **kw)
        if model.training and next(calls) == 25:
            return loss * float("nan"), dict(terms, commitment=terms["commitment"] * float("nan"))
        return loss, terms
    monkeypatch.setattr(script, "rvq_loss", poisoned)
    store = tmp_path / "store"
    assert script.main(["--store", f"dir:{store}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
                        "--batch-size", "2", "--warmup", "1", "--checkpoint-every", "30", "--val-every", "100",
                        "--workers", "0", "--trained-channels", "body,head_rotation,face", "--architecture", "rvq",
                        "--stage", "tokenizer", "--run", "nf", "--hidden", "16", "--code-dim", "8", "--codebook", "16",
                        "--stages", "2", "--down-layers", "1", "--steps", "30", "--quantizer-dropout", "0"] + JOB_FLAGS) == 0
    log = json.loads((store / "training-runs/nf/log/step-00000030.json").read_text())
    assert log[-1]["skipped_steps"] == 1 and [e["step"] for e in log if e.get("skipped")] == [26]


def test_the_commitment_guard_compares_each_step_with_steps_of_the_same_stage_count(tmp_path, monkeypatch):
    """Quantiser dropout: one-stage batches have a far larger commitment than full ones; a pooled median would skip
    them as spikes. Here every third step uses one stage with 100x the commitment: none may be skipped."""
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = store_with_manifest(tmp_path / "store")
    script = load_script()
    real, calls = script.rvq_loss, iter(range(10 ** 6))

    def staged(model, motion, **kw):
        if not model.training:
            return real(model, motion, **kw)
        one = next(calls) % 3 == 0
        loss, terms = real(model, motion, stages=1 if one else 2)
        return loss, dict(terms, commitment=terms["commitment"] * 0 + (100. if one else 1.), stages=1. if one else 2.)
    monkeypatch.setattr(script, "rvq_loss", staged)
    store = tmp_path / "store"
    assert script.main(["--store", f"dir:{store}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
                        "--batch-size", "2", "--warmup", "1", "--checkpoint-every", "90", "--val-every", "100",
                        "--workers", "0", "--trained-channels", "body,head_rotation,face", "--architecture", "rvq",
                        "--stage", "tokenizer", "--run", "st", "--hidden", "16", "--code-dim", "8", "--codebook", "16",
                        "--stages", "2", "--down-layers", "1", "--steps", "90"] + GUARDS) == 0
    log = json.loads((store / "training-runs/st/log/step-00000090.json").read_text())
    assert log[-1]["skipped_commitment"] == 0


def test_a_run_whose_every_step_spikes_stops_itself_as_diverging(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="the run is diverging"):
        run_with_spikes(tmp_path, monkeypatch, JOB_FLAGS, steps=200, name="div", spikes=set(range(26, 10 ** 6)))


def test_without_the_guards_the_same_injection_poisons_the_codebooks(tmp_path, monkeypatch):
    snaps, _, _ = run_with_spikes(tmp_path, monkeypatch, [], name="plain")
    k = SPIKES[0]
    grow = max(float(v.norm(dim=-1).max()) for n, v in snaps[k + 1]["books"].items() if n.endswith(".codes"))
    base = max(float(v.norm(dim=-1).max()) for n, v in snaps[k]["books"].items() if n.endswith(".codes"))
    assert grow > 100 * base


def test_gradient_spike_skipping_alone_still_lets_a_spike_into_the_codebooks(tmp_path, monkeypatch):
    """The diagnosed flaw of d4's guard (the update ran in the forward): documented, not fixed in that mode."""
    snaps, _, _ = run_with_spikes(tmp_path, monkeypatch, ["--skip-grad-spikes", "8"], name="gradonly")
    k = SPIKES[0]
    assert not same(snaps[k]["books"], snaps[k + 1]["books"])


def test_the_cap_alone_keeps_an_accepted_spike_out_of_the_codebooks(tmp_path, monkeypatch):
    snaps, log, _ = run_with_spikes(tmp_path, monkeypatch, ["--defer-codebook-updates", "--codebook-write-cap", "10"],
                                    name="caponly")
    k = SPIKES[0]
    assert not same(snaps[k]["weights"], snaps[k + 1]["weights"])              # the step was accepted (no skip guard)
    base = max(float(v.norm(dim=-1).max()) for n, v in snaps[k]["books"].items() if n.endswith(".codes"))
    after = max(float(v.norm(dim=-1).max()) for n, v in snaps[k + 2]["books"].items() if n.endswith(".codes"))
    assert after < 10 * max(base, 1.) and log[-1]["refused_codebook_writes"] > 0


def test_deferral_alone_trains_exactly_as_before(tmp_path, monkeypatch):
    runs = []
    for i, flags in enumerate(([], ["--defer-codebook-updates"])):
        monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / f"cache{i}"))
        root = tmp_path / f"s{i}"
        digest = store_with_manifest(root)
        script = load_script()
        assert script.main(["--store", f"dir:{root}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
                            "--batch-size", "2", "--warmup", "1", "--checkpoint-every", "6", "--val-every", "100",
                            "--workers", "0", "--trained-channels", "body,head_rotation,face", "--architecture", "rvq",
                            "--stage", "tokenizer", "--run", "d", "--hidden", "16", "--code-dim", "8", "--codebook",
                            "16", "--stages", "2", "--down-layers", "1", "--steps", "6"] + flags) == 0
        saved = torch.load(io.BytesIO((root / "training-runs/d/checkpoints/step-00000006.pt").read_bytes()),
                           map_location="cpu", weights_only=False)
        runs.append(saved)
    for part in ("model", "ema"):
        assert runs[0][part].keys() == runs[1][part].keys()
        assert all(torch.equal(runs[0][part][k], runs[1][part][k]) for k in runs[0][part])
    assert runs[0]["config_sha256"] == runs[1]["config_sha256"]                 # no config field: d2's SHA is kept


@pytest.mark.parametrize("flags, message", [
    (["--skip-commitment-spikes", "20"], "need --defer-codebook-updates"),
    (["--codebook-write-cap", "10"], "need --defer-codebook-updates"),
    (["--defer-codebook-updates", "--codebook-write-cap", "-1"], ">= 0"),
])
def test_the_guards_refuse_incomplete_or_negative_settings(tmp_path, monkeypatch, flags, message):
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = store_with_manifest(tmp_path / "store")
    script = load_script()
    with pytest.raises(SystemExit, match=message):
        script.main(["--store", f"dir:{tmp_path / 'store'}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
                     "--workers", "0", "--trained-channels", "body,head_rotation,face", "--architecture", "rvq",
                     "--stage", "tokenizer", "--run", "x", "--steps", "1", "--batch-size", "2", "--hidden", "16",
                     "--code-dim", "8", "--codebook", "16", "--down-layers", "1"] + flags)


def test_the_guards_are_refused_outside_the_rvq_tokenizer_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGN_CACHE_DIR", str(tmp_path / "cache"))
    digest = store_with_manifest(tmp_path / "store")
    script = load_script()
    with pytest.raises(SystemExit, match="rvq tokenizer stage"):
        script.main(["--store", f"dir:{tmp_path / 'store'}", "--manifest-key", "manifest.json", "--manifest-sha256", digest,
                     "--workers", "0", "--trained-channels", "body,head_rotation,face", "--architecture", "vq",
                     "--stage", "tokenizer", "--run", "x", "--steps", "1", "--defer-codebook-updates"])


def test_a_stage_count_skipped_on_most_of_its_steps_stops_the_run_even_without_a_long_streak(tmp_path, monkeypatch):
    """Two of every three steps spike: never 100 in a row, but the commitment guard would lock that count out."""
    with pytest.raises(SystemExit, match="over half of the last"):
        run_with_spikes(tmp_path, monkeypatch, JOB_FLAGS, steps=200, name="lock",
                        spikes={k for k in range(26, 10 ** 6) if k % 3})


def test_dead_codes_are_reseeded_only_from_kept_tokens():
    batch, config = batch_and_config()
    from signtranslator.generation.text_to_motion import diffusion_targets
    torch.manual_seed(0)
    model = MotionRVQ(config).train()
    with torch.no_grad():
        for p, _ in model.parts:
            model.quantizers[p].code_mass[:, :6] = 1e-6                  # dead codes in every stage of every part
        latents = model.encode(diffusion_targets(config.motion, batch))
        for v in latents.values():
            v[0] = v[0] * 1e6                                            # one example's tokens are spikes
        _, codes, inputs = model.quantize(latents)
        model.update_codebooks(inputs, codes, model.token_valid(batch.frame_valid),
                               cap=torch.full((len(model.parts),), 50.))
    top = max(float(model.quantizers[p].codes.norm(dim=-1).max()) for p, _ in model.parts)
    assert top < 100.                                                    # no re-seeded code is a spike latent


def test_the_gradient_guard_alone_keeps_a_deferred_spike_out_after_its_warm_up(tmp_path, monkeypatch):
    """The grad guard starts at step 500: a spike at step 510 with no commitment guard is skipped by it."""
    snaps, log, _ = run_with_spikes(tmp_path, monkeypatch, ["--defer-codebook-updates", "--skip-grad-spikes", "8",
                                                            "--codebook-write-cap", "10"], steps=515, name="grad",
                                    spikes={510})
    assert same(snaps[510]["books"], snaps[511]["books"]) and same(snaps[510]["weights"], snaps[511]["weights"])
    assert log[-1]["skipped_steps"] >= 1 and 510 in [e["step"] for e in log if e.get("skipped")]
