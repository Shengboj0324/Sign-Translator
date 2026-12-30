"""Release candidate entry point (scripts/rc_translate.py): its arguments, the configuration's checks, the word caches'
merge, the composition equal bit for bit to the official export path (``round15_compose_eval.py --export-only`` at
predicted timing) on the round-15 synthetic store, the record, words generated here for an entry no cache holds, draw
consensus, ``--from-state``, and an end-to-end render smoke (local Blender only)."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import scripts.rc_translate as rc
import scripts.round15_compose_eval as ce
from tests.test_round15_compose_eval import export_setup
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "configs" / "rc0" / "official.json"
CANDIDATES = sorted((ROOT / "configs" / "rc0" / "candidates").glob("*.json"))
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
LABELS = ["CUT", "ONION", "SALT", "HEAT", "KNIFE", "HALF", "NOW"]        # tests/test_round15_compose_eval.export_setup's


def official():
    return json.loads(OFFICIAL.read_text())


def write(tmp_path, config, name="c.json"):
    path = tmp_path / name
    path.write_text(json.dumps(config))
    return path


# ---- arguments ----------------------------------------------------------------------------------------------------

def test_bare_text_is_the_translate_command():
    args = rc.parse_args(["Thank you.", "--out", "v.mp4"])
    assert args.command == "translate" and args.text == "Thank you." and args.out == "v.mp4"
    assert args.missing == "generate" and args.device == "cpu" and args.nice == 10 and not args.allow_candidate
    # translate's default is RC0 (candidate v6 when its five verdicts switch it on, else candidate v5, v4, v3, v2 or the official form)
    assert args.config == "rc0" and rc.config_path(args.config) == rc.RC0_TARGET == rc.CANDIDATE_V6
    assert Path(rc.parse_args(["verify"]).config) == OFFICIAL and rc.parse_args(["verify"]).count == 20


@pytest.mark.parametrize("argv, message", [
    (["Thank you."], "--out is required"),
    (["Thank you.", "--out", "v.mov"], ".mp4"),
    (["translate", "--out", "v.mp4"], "not both"),
    (["Thank you.", "--from-state", "s.npz", "--out", "v.mp4"], "not both"),
    (["Thank you.", "--no-render", "--out", "v.mp4", "--state-out", "s.npz"], "drop --out"),
    (["Thank you.", "--no-render"], "--state-out"),
    (["Thank you.", "--sha256", "a" * 64, "--out", "v.mp4"], "--from-state"),
    (["   ", "--out", "v.mp4"], "empty"),
    (["Thank you.", "--out", "v.mp4", "--missing", "drop"], "invalid choice"),
    (["Thank you.", "--out", "v.mp4", "--device", "mps"], "invalid choice"),
    (["verify", "--count", "0"], "at least 1"),
    (["build-bundle"], "--out"),
])
def test_bad_arguments_are_refused(argv, message, capsys):
    with pytest.raises(SystemExit):
        rc.parse_args(argv)
    assert message in capsys.readouterr().err


# ---- configuration ------------------------------------------------------------------------------------------------

def test_the_shipped_configurations_are_valid_and_candidates_differ_only_in_composition():
    base = official()
    assert rc.config_errors(base) == [] and base["status"] == "official"
    assert (base["composition"]["core_margin"], base["composition"]["core_squeeze_cap"]) == (.1, None)
    assert base["words"]["best_of"] == 16 and base["words"]["decoder_gains"] is True
    assert base["avatar"]["resolution"] == 768 and base["draw_consensus"] is None
    assert len(CANDIDATES) == 3
    for path in CANDIDATES:
        c = json.loads(path.read_text())
        assert rc.config_errors(c) == [] and c["status"] == "candidate" and c["composition"]["core_margin"] == 0.
        assert {k for k in c if c[k] != base[k]} == {"name", "status", "description", "sources", "composition"}
    caps = sorted(str(json.loads(p.read_text())["composition"]["core_squeeze_cap"]) for p in CANDIDATES)
    assert caps == ["1.25", "1.5", "None"]


def test_a_candidate_needs_the_explicit_flag(tmp_path):
    path = CANDIDATES[0]
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.load_config(path)
    config, sha = rc.load_config(path, allow_candidate=True)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest() and config["status"] == "candidate"


@pytest.mark.parametrize("change, message", [
    (lambda c: c["vocabulary"].update(extension={"module": "fingerspelling"}), "not merged"),
    (lambda c: c["composition"].update(core_squeeze_cap=.9), "at least 1"),
    (lambda c: c["composition"].update(core_margin=-.1), "core_margin"),
    (lambda c: c["composition"].update(core_margin=float("nan")), "core_margin"),
    (lambda c: c["composition"].update(timing="asllrp"), "sign-fitted"),
    (lambda c: c["composition"].update(length="true"), "predicted"),
    (lambda c: c["words"].update(best_of=17), "best_of"),
    (lambda c: c["words"].update(caches=[]), "non-empty"),
    (lambda c: c["words"]["caches"][0].update(sha256="x"), "64-hex"),
    (lambda c: c.update(extra=1), "unknown ['extra']"),
    (lambda c: c.update(status="draft"), "status"),
    (lambda c: c.update(draw_consensus=dict(draws=[c["words"]["caches"]] * 2)), "at least 3"),
    (lambda c: c.update(draw_consensus=dict(draws=[c["words"]["caches"]] * 3, scale=dict(body=-1, hands=1))), "scale"),
    (lambda c: c["avatar"].update(resolution=767), "even"),
    (lambda c: c.update(kind="other"), "not a sign-translator-rc-config"),
])
def test_configuration_errors(tmp_path, change, message):
    c = official()
    change(c)
    errors = rc.config_errors(c)
    assert errors and any(message in e for e in errors), errors
    with pytest.raises(SystemExit):
        rc.load_config(write(tmp_path, c), allow_candidate=True)


def test_the_config_hash_is_canonical():
    c = official()
    shuffled = json.loads(json.dumps(c, sort_keys=True))
    assert rc.canonical_sha256(c) == rc.canonical_sha256(shuffled)
    c["composition"]["core_margin"] = 0.
    assert rc.canonical_sha256(c) != rc.canonical_sha256(shuffled)


# ---- word caches --------------------------------------------------------------------------------------------------

def cache_index(config, entries, **settings):
    w, v = config["words"], config["vocabulary"]
    s = dict(checkpoint_key=w["generator_checkpoint_key"], generator_mix_sha256=w["generator_mix_sha256"], guidance=w["guidance"],
             part_temperature=w["part_temperature"], recognizer_run=w["scorer"], recognizer_checkpoint=w["scorer_checkpoint_key"],
             samples=w["samples"], choose=[4, 8, 16], vocabulary_mix=dict(key=v["mix_key"], sha256=v["mix_sha256"]),
             corpora=list(v["corpora"]))
    s.update(settings)
    rows = [dict(entry=e, label=e.upper(), scorer="recogniser", seconds=1., chosen={"16": dict(
        index=k, seed=k, score=-1., state_key=f"s/{e}-{sha[:4]}.npz", state_sha256=sha)}) for e, (k, sha) in entries.items()]
    return dict(settings=s, entries=rows)


def put(store, key, payload):
    data = json.dumps(payload).encode()
    store.put(key, data)
    return dict(key=key, sha256=hashlib.sha256(data).hexdigest())


def test_caches_merge_in_order_and_refuse_disagreement_or_another_recipe(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    c = official()
    a = put(store, "a.json", cache_index(c, {"go": (1, "a" * 64), "eat": (2, "b" * 64)}))
    b = put(store, "b.json", cache_index(c, {"eat": (2, "b" * 64), "sit": (0, "c" * 64)}))
    words = rc.cache_words(store, [a, b], c)
    assert sorted(words) == ["eat", "go", "sit"] and words["eat"]["cache"] == "a.json" and words["sit"]["cache"] == "b.json"
    assert words["go"]["index"] == 1 and words["go"]["label"] == "GO"
    clash = put(store, "c.json", cache_index(c, {"eat": (3, "d" * 64)}))
    with pytest.raises(SystemExit, match="different chosen samples"):
        rc.cache_words(store, [a, clash], c)
    for settings, name in ((dict(guidance=2.), "guidance"), (dict(no_decoder_gains=True), "decoder_gains"),
                           (dict(choose=[4, 8]), "choose"), (dict(corpora=["x"]), "corpora"),
                           (dict(recognizer_run="sign-recognizer-v2"), "recognizer_run")):
        other = put(store, f"o-{name}.json", cache_index(c, {"go": (1, "a" * 64)}, **settings))
        with pytest.raises(SystemExit, match=name):
            rc.cache_words(store, [other], c)
    tampered = dict(a, sha256="0" * 64)
    with pytest.raises(SystemExit, match="pinned"):
        rc.cache_words(store, [tampered], c)


def test_the_caching_store_is_read_only_and_keeps_objects(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "inner")
    inner.put("k/x.bin", b"abc")
    store = rc.CachingStore(inner, tmp_path / "objects")
    assert store.get("k/x.bin") == b"abc" and store.exists("k/x.bin")
    (tmp_path / "inner" / "k" / "x.bin").unlink()
    assert store.get("k/x.bin") == b"abc"                       # kept on disk
    with pytest.raises(RuntimeError, match="read-only"):
        store.put("k/y.bin", b"z")


# ---- the synthetic world: composition, record, generation ---------------------------------------------------------

@pytest.fixture
def world(tmp_path, stage2_store, monkeypatch):  # noqa: F811
    """The official export at predicted timing on the round-15 synthetic store, a configuration of the same recipe and
    its bundle."""
    import round15_stage2_fit as fit
    from s2_lib import load_manifest_at
    from signtranslator.generation import composition_v2 as cv2
    from fit_tokenizer_gains import decoder_gains_key
    from tests.test_round20_eval import put_gains
    store, sha, s1, oracle, argv = stage2_store
    put_gains(store)                                     # the tiny prior's tokenizer has accepted gains, as W14b's does
    monkeypatch.setattr(cv2, "fit_duration_model", lambda manifest: dict(        # the fixture has no How2Sign train text
        corpus=cv2.H2S, partition="train", records=18, intercept=.4, slope=.5, median_abs_error=1.))
    args, export, info = export_setup(tmp_path, store, sha, monkeypatch, signs_of=(0, 1, 2, 3))
    assert ce.main(args + ["--predicted-duration", "--export-prefix", "x/p", *export, "--export-forms",
                           f"core_crossfade{ce.PREDICTED}", "--export-only", "--output-key", "e/x.json"]) == 0
    exported = json.loads(store.get("x/p/index.json"))
    cache = json.loads(store.get("cache/w/index.json"))
    s = cache["settings"]
    model, _ = fit.fit_model(fit.agc._store(f"dir:{tmp_path / 'store'}"), "mix.json", sha, tuple(s["corpora"]))
    duration = cv2.fit_duration_model(load_manifest_at(store, "mix.json", sha))
    store.put("r.pt", b"recogniser weights")
    store.put("training-runs/sign-recognizer-v3d/best.json", b'{"checkpoint_key": "r.pt"}')
    gains_key = decoder_gains_key("training-runs/tok/checkpoints/step-00000001.pt")
    c = official()
    c["vocabulary"].update(mix_key="mix.json", mix_sha256=sha, corpora=s["corpora"])
    c["stage2_model_sha256"] = model["sha256"]
    c["duration_model"] = dict(intercept=duration["intercept"], slope=duration["slope"], records=duration["records"])
    c["words"].update(generator_checkpoint_key="prior.pt", generator_checkpoint_sha256=hashlib.sha256(store.get("prior.pt")).hexdigest(),
                      generator_mix_sha256=s["generator_mix_sha256"], samples=3, best_of=3, scorer_checkpoint_key="r.pt",
                      scorer_checkpoint_sha256=hashlib.sha256(b"recogniser weights").hexdigest(),
                      caches=[dict(key="cache/w/index.json", sha256=info["cache_sha"])], decoder_gains_key=gains_key,
                      decoder_gains_sha256=hashlib.sha256(store.get(gains_key)).hexdigest(),
                      scorer_run_sha256=hashlib.sha256(store.get("training-runs/sign-recognizer-v3d/best.json")).hexdigest(),
                      scorer_labels_sha256=rc.canonical_sha256(LABELS))
    import render_avatar as ra
    c["avatar"] = dict(resolution=96, render_settings_sha256=rc.render_settings_core_sha256(96, BLENDER),
                       blender_version=ra.blender_version(BLENDER), code_digest=rc.avatar_code_digest())
    monkeypatch.setattr(rc, "OFFICIAL_CONFIG_SHA256", rc.canonical_sha256(c))   # this world's official configuration
    path = write(tmp_path, c, "config.json")
    config, config_sha = rc.load_config(path)
    rstore = rc.open_store(f"dir:{tmp_path / 'store'}", tmp_path / "work")
    bundle = rc.build_bundle(rstore, config, config_sha, fit_store=fit.agc._store(f"dir:{tmp_path / 'store'}"))
    bpath = tmp_path / "bundle.json"
    bpath.write_text(json.dumps(bundle, sort_keys=True))
    common = ["--config", str(path), "--work-dir", str(tmp_path / "work"), "--store", f"dir:{tmp_path / 'store'}",
              "--bundle", str(bpath)]
    return dict(store=store, rstore=rstore, config=config, path=path, bundle=bundle, bpath=bpath, exported=exported,
                common=common, tmp=tmp_path, cache=cache)


def test_the_composition_is_the_official_export_bit_for_bit(world):
    rows = [r for r in world["exported"]["states"] if not r["empty"]]
    assert rows
    for r in rows:
        plan = rc.plan_text(world["bundle"], r["text"])
        assert plan["entries"] == [w["word"] for w in r["words"]]
        states, sources = rc.resolve_words(plan["entries"], world["bundle"], world["config"], world["rstore"],
                                           world["tmp"] / "work", missing="fail", device="cpu")
        state, frame_plan, segments = rc.compose(world["bundle"], world["config"], plan, states, r["text"],
                                                 sample_id=r["sample_id"])
        assert frame_plan["frames"] == r["frames"] == len(state.timestamps)
        assert [(s["lo"], s["hi"]) for s in segments] == [(w["lo"], w["hi"]) for w in r["words"]]
        assert state.save(world["tmp"] / f"{r['clip']}.npz") == r["state_sha256"]
        assert all(sources[w]["source"] == "stored" for w in plan["entries"])


def test_a_bundle_for_another_configuration_or_tampered_is_refused(world):
    other = copy.deepcopy(world["config"])
    other["composition"]["core_margin"] = 0.
    with pytest.raises(SystemExit, match="another configuration"):
        rc.load_bundle(world["bpath"], other)
    bad = dict(world["bundle"], vocabulary=dict(world["bundle"]["vocabulary"], zebra=1.))
    (world["tmp"] / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="intact"):
        rc.load_bundle(world["tmp"] / "bad.json", world["config"])
    wrong = copy.deepcopy(world["config"])
    wrong["stage2_model_sha256"] = "0" * 64
    import round15_stage2_fit as fit
    with pytest.raises(SystemExit, match="stage-2 model"):
        rc.build_bundle(world["rstore"], wrong, "x", fit_store=fit.agc._store(f"dir:{world['tmp'] / 'store'}"))


def test_translate_writes_the_state_and_a_complete_record(world):
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    out = world["tmp"] / "out" / "a.state.npz"
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), *world["common"]]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["kind"] == rc.RECORD_KIND and rec["mode"] == "translate" and rec["text"] == text and "Deaf" in rec["notice"]
    assert rec["config"]["file_sha256"] == hashlib.sha256(world["path"].read_bytes()).hexdigest()
    assert rec["config"]["sha256"] == rc.canonical_sha256(world["config"]) and rec["config"]["status"] == "official"
    assert rec["bundle"]["sha256"] == world["bundle"]["sha256"]
    assert rec["models"]["prior"]["checkpoint_key"] == "prior.pt" and rec["models"]["stage2_model_sha256"] == \
        world["config"]["stage2_model_sha256"] and rec["models"]["duration_model"]["records"] == world["config"]["duration_model"]["records"]
    assert len(rec["provenance"]["code_digest"]) == 64 and "torch" in rec["provenance"]["environment"]
    assert rec["selection"]["entries"] == [w["entry"] for w in rec["words"]]
    assert all(w["source"] == "stored" and w["cache"] == "cache/w/index.json" for w in rec["words"])
    assert rec["plan"]["frames"] == rec["state"]["frames"] == sum(rec["plan"]["cores"]) + sum(rec["plan"]["gaps"])
    assert rec["state"]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert {"bundle", "plan", "words", "compose", "total"} <= set(rec["timing_seconds"]) and "video" not in rec
    assert "warnings" not in rec
    again = world["tmp"] / "out" / "b.state.npz"                      # deterministic: the same state
    assert rc.main(["translate", text, "--no-render", "--state-out", str(again), *world["common"]]) == 0
    assert hashlib.sha256(again.read_bytes()).digest() == hashlib.sha256(out.read_bytes()).digest()
    with pytest.raises(SystemExit, match="overwrite"):
        rc.main(["translate", text, "--no-render", "--state-out", str(out), *world["common"]])


def test_a_candidate_configuration_is_marked_in_the_record(world):
    c = copy.deepcopy(world["config"])
    c.update(status="candidate", name="rc-test-candidate")
    c["composition"].update(core_margin=0., core_squeeze_cap=1.25)
    path = write(world["tmp"], c, "cand.json")
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    common = [a if a != str(world["path"]) else str(path) for a in world["common"]]
    common = common[:common.index("--bundle")]                     # its own bundle, built on first use
    out = world["tmp"] / "cand" / "a.state.npz"
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.main(["translate", text, "--no-render", "--state-out", str(out), *common])
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), "--allow-candidate", *common]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["config"]["status"] == "candidate" and rec["warnings"] and "squeeze_cap" in rec["plan"]
    assert rec["plan"]["squeeze_cap"]["cap"] == 1.25


def test_an_uncached_word_is_generated_here_once_or_refused(world, monkeypatch):
    import scripts.round20_word_cache as cw
    missing = sorted(set(world["bundle"]["vocabulary"]) - set(world["bundle"]["words"]))
    assert missing, "the fixture's vocabulary is all cached"
    word = missing[0]
    out = world["tmp"] / "gen" / "a.state.npz"
    with pytest.raises(SystemExit, match="no stored generation"):
        rc.main(["translate", word, "--no-render", "--state-out", str(out), "--missing", "fail", *world["common"]])
    assert rc.main(["translate", word, "--no-render", "--state-out", str(out), *world["common"]]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    (row,) = rec["words"]
    assert row["entry"] == word and row["source"] == "generated_here" and row["cache"] == "generated here (cpu)"
    from round20_lib import entry_label
    label = entry_label(word, LABELS)
    assert row["scorer"] == ("recogniser" if label else "prior_pmi") and row["label"] == label and 0 <= row["index"] < 3
    from round20_lib import entry_seed
    from signtranslator.generation.rerank import rerank_seeds
    assert row["seed"] == rerank_seeds(entry_seed(word), 3)[row["index"]]
    monkeypatch.setattr(cw, "sample_entry", lambda *a, **k: (_ for _ in ()).throw(AssertionError("generated twice")))
    again = world["tmp"] / "gen" / "b.state.npz"
    assert rc.main(["translate", word, "--no-render", "--state-out", str(again), *world["common"]]) == 0
    assert again.read_bytes() == out.read_bytes()


def test_a_sentence_without_known_words_writes_its_record_and_stops(world):
    out = world["tmp"] / "none" / "a.state.npz"
    with pytest.raises(SystemExit, match="nothing to sign"):
        rc.main(["translate", "zzz qqq", "--no-render", "--state-out", str(out), *world["common"]])
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["empty"] and rec["selection"]["entries"] == [] and rec["selection"]["unmatched"] == ["zzz", "qqq"]
    assert not out.exists()


def test_draw_consensus_composes_every_draw_and_keeps_the_central_one(world):
    from tests.test_generation_signing_space import signer_state
    base = signer_state(0, frames=20, amplitude=.4)

    def nudged(scale, seed):
        from dataclasses import replace
        rng = np.random.default_rng(seed)
        body = base.channels["body"]
        moved = replace(body, values=body.values + rng.normal(scale=scale, size=body.values.shape))
        return replace(base, channels=dict(base.channels, body=moved), sample_id=f"n{seed}")
    states = [nudged(.02, 1), base, nudged(.02, 2), nudged(.6, 3)]
    pick = rc.consensus_choice(states)
    assert pick["pick"] == 1 and len(pick["distances"]) == 4 and pick["distances"][3] == max(pick["distances"])
    assert rc.consensus_choice(states, dict(body=1., hands=1.))["pick"] == 1
    with pytest.raises(ValueError, match="frame plan"):
        rc.consensus_choice([base, signer_state(1, frames=21)])
    c = copy.deepcopy(world["config"])                       # three identical draws: all at distance 0, the first kept
    c["draw_consensus"] = dict(draws=[c["words"]["caches"]] * 3)
    c.update(name="rc-test-consensus", status="candidate")
    path = write(world["tmp"], c, "consensus.json")
    import round15_stage2_fit as fit
    config, sha = rc.load_config(path, allow_candidate=True)
    bundle = rc.build_bundle(world["rstore"], config, sha, fit_store=fit.agc._store(f"dir:{world['tmp'] / 'store'}"))
    (world["tmp"] / "cb.json").write_text(json.dumps(bundle))
    common = [str(path) if a == str(world["path"]) else str(world["tmp"] / "cb.json") if a == str(world["bpath"]) else a
              for a in world["common"]]
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    out = world["tmp"] / "cons" / "a.state.npz"
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), "--allow-candidate", *common]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["draw_consensus"]["pick"] == 0 and rec["draw_consensus"]["distances"] == [0., 0., 0.]


def test_from_state_renders_a_stored_state_and_checks_its_hash(world, tmp_path):
    from tests.test_generation_signing_space import signer_state
    src = tmp_path / "given.npz"
    sha = signer_state(2, frames=10).save(src)
    with pytest.raises(SystemExit, match="does not match"):
        rc.main(["translate", "--from-state", str(src), "--sha256", "0" * 64, "--no-render", "--state-out",
                 str(tmp_path / "o1.npz"), *world["common"]])
    assert rc.main(["translate", "--from-state", str(src), "--sha256", sha, "--no-render", "--state-out",
                    str(tmp_path / "o2.npz"), *world["common"]]) == 0
    rec = json.loads((tmp_path / "o2.json").read_text())
    assert rec["mode"] == "from_state" and rec["source_state"]["sha256"] == sha and rec["text"] is None
    assert rec["state"]["frames"] == 10 and "selection" not in rec


@pytest.mark.skipif(not BLENDER.exists(), reason="local Blender is not installed")
def test_end_to_end_smoke_renders_a_video_with_its_record(world, tmp_path):
    """The render step of the entry point on a state the rig can pose (the synthetic store's word clips use a test
    convention the renderer refuses; the real path, text to video, is the demo set's, docs/RC0_DEMO.md)."""
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    from signtranslator.avatar_render.retarget_check import raised_arm_points, state_from_points
    rig = load_makehuman_rig(ROOT / "Sign Translator Stage Documentation/evidence/w1-w2-2026-09-26/source-intake" / "makehuman")
    world_points, visible, hands = raised_arm_points(rig, "Left", frames=4)
    world_points[1:, 13:16:2] += [.0, -.5, .5]
    src = tmp_path / "posable.npz"
    sha = state_from_points(np.arange(4) / 24., world_points, visible, hands, sample_id="rc-smoke").save(src)
    video = tmp_path / "smoke" / "v.mp4"
    assert rc.main(["translate", "--from-state", str(src), "--sha256", sha, "--out", str(video), "--nice", "0",
                    *world["common"]]) == 0
    rec = json.loads(video.with_suffix(".json").read_text())
    v = rec["video"]
    assert video.stat().st_size > 0 and v["sha256"] == hashlib.sha256(video.read_bytes()).hexdigest()
    assert v["resolution"] == 96 and v["frames"] == rec["state"]["frames"] == 4 and len(v["render_settings_sha256"]) == 64
    assert v["acceptance"] and v["mirror"] and v["max_clock_error_seconds"] is not None and "render" in rec["timing_seconds"]
    assert not (Path(v["render_dir"]) / "frames").exists() and (Path(v["render_dir"]) / "verification.json").exists()
    with pytest.raises(SystemExit, match="overwrite"):
        rc.main(["translate", "--from-state", str(src), "--out", str(video), *world["common"]])


# ---- the demo set -------------------------------------------------------------------------------------------------

def test_the_committed_demo_set_follows_its_rule():
    import scripts.rc0_demo as demo
    d = json.loads((ROOT / "configs" / "rc0" / "demo_set.json").read_text())
    rows = d["sentences"]
    assert len(rows) == demo.PICK + len(demo.NEW) and len({r["id"] for r in rows}) == len(rows)
    assert d["rule"]["seed"] == demo.SEED and d["rule"]["d20"]["sha256"] == demo.D20[1]
    assert d["rule"]["rater_export"]["sha256"] == rc.EXPORT_INDEX[1]
    d20 = [r for r in rows if r["id"].startswith("d20-")]
    assert len(d20) == demo.PICK and all(r["signer_component"] in ("c01", "c03", "c05") for r in d20)
    assert [r["text"] for r in rows if r["id"].startswith("new-")] == list(demo.NEW)
    assert all(r["why_allowed"] for r in rows) and not set(r["sign"] for r in d20) & set(d["rule"]["excluded_readme"])
    assert all(demo.PREFIX.endswith("/round20/rc0-demo") for _ in [0])


# ---- review fixes: official pin, up-front refusals, pins, golden refactor, verify, select, cache key ------------------

def test_the_official_configuration_is_pinned_by_its_canonical_hash():
    c = official()
    assert rc.canonical_sha256(c) == rc.OFFICIAL_CONFIG_SHA256 and rc.is_official(c)
    config, _ = rc.load_config(OFFICIAL)
    assert rc.effective_status(config) == "official"


def test_a_file_that_claims_official_but_differs_is_a_candidate(tmp_path):
    c = official()
    c["composition"]["core_margin"] = 0.               # still says "official"
    assert c["status"] == "official" and not rc.is_official(c) and rc.effective_status(c) == "candidate"
    path = write(tmp_path, c)
    with pytest.raises(SystemExit, match="not the pinned official configuration"):
        rc.load_config(path)
    rc.load_config(path, allow_candidate=True)          # runs only as a candidate
    with pytest.raises(SystemExit, match="pinned official"):
        rc.verify(rc.parse_args(["verify", "--config", str(path), "--work-dir", str(tmp_path / "w"), "--store",
                                 f"dir:{tmp_path}"]))


def test_a_claimed_official_world_config_is_recorded_as_candidate(world, monkeypatch):
    monkeypatch.setattr(rc, "OFFICIAL_CONFIG_SHA256", "0" * 64)
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    out = world["tmp"] / "claim" / "a.state.npz"
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.main(["translate", text, "--no-render", "--state-out", str(out), *world["common"]])
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), "--allow-candidate", *world["common"]]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["config"]["status"] == "candidate" and rec["config"]["declared_status"] == "official"
    assert "not the pinned official" in rec["warnings"][0]


def test_an_existing_record_is_refused_before_anything_is_written(world):
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    out = world["tmp"] / "pre" / "a.state.npz"
    out.parent.mkdir()
    out.with_suffix(".json").write_text("{}")
    with pytest.raises(SystemExit, match="a.state.json exists"):
        rc.main(["translate", text, "--no-render", "--state-out", str(out), *world["common"]])
    assert not out.exists() and out.with_suffix(".json").read_text() == "{}"


def test_created_utc_is_utc(world):
    import datetime as dt
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    out = world["tmp"] / "utc" / "a.state.npz"
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), *world["common"]]) == 0
    stamp = json.loads(out.with_suffix(".json").read_text())["created_utc"]
    when = dt.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    assert abs((dt.datetime.now(dt.timezone.utc) - when).total_seconds()) < 600


@pytest.mark.parametrize("setting, value", [
    ("checkpoint_key", "other.pt"), ("generator_mix_sha256", "e" * 64), ("guidance", 2.),
    ("part_temperature", {"body": 1.}), ("recognizer_run", "sign-recognizer-v2"), ("recognizer_checkpoint", "x.pt"),
    ("samples", 8), ("vocabulary_mix", {"key": "m", "sha256": "f" * 64}), ("corpora", ["x"]), ("no_decoder_gains", True),
    ("choose", [4, 8]), ("vocabulary_extra", {"sha256": "1" * 64, "top": 10}),
])
def test_each_cache_setting_is_checked(setting, value):
    c = official()
    settings = cache_index(c, {})["settings"]
    rc.check_cache_settings(settings, c)
    with pytest.raises(SystemExit, match="decoder_gains" if setting == "no_decoder_gains" else setting):
        rc.check_cache_settings(dict(settings, **{setting: value}), c)


@pytest.mark.parametrize("change, message", [
    (lambda c: c["composition"].update(variant="core_chained"), "core_crossfade"),
    (lambda c: c["words"].update(generator_checkpoint_sha256="abc"), "generator_checkpoint_sha256"),
    (lambda c: c["words"].update(scorer_checkpoint_sha256="abc"), "scorer_checkpoint_sha256"),
    (lambda c: c["words"].update(decoder_gains_sha256="abc"), "decoder_gains_sha256"),
    (lambda c: c["words"].update(scorer_run_sha256="abc"), "scorer_run_sha256"),
    (lambda c: c["words"].update(scorer_labels_sha256="abc"), "scorer_labels_sha256"),
    (lambda c: c["vocabulary"].update(mix_sha256="abc"), "vocabulary"),
    (lambda c: c.update(stage2_model_sha256="abc"), "stage2_model_sha256"),
    (lambda c: c["avatar"].update(render_settings_sha256="abc"), "avatar"),
    (lambda c: c["avatar"].pop("blender_version"), "avatar"),
    (lambda c: c["avatar"].update(code_digest="abc"), "code_digest"),
])
def test_pin_formats_are_checked(change, message):
    c = official()
    change(c)
    assert any(message in e for e in rc.config_errors(c)), rc.config_errors(c)


def _swap_pin(world, monkeypatch, section, key, value):
    c = copy.deepcopy(world["config"])
    (c[section] if section else c)[key] = value
    monkeypatch.setattr(rc, "OFFICIAL_CONFIG_SHA256", rc.canonical_sha256(c))
    return c


@pytest.mark.parametrize("key", ["generator_checkpoint_sha256", "scorer_checkpoint_sha256", "scorer_run_sha256",
                                 "decoder_gains_sha256", "scorer_labels_sha256"])
def test_generation_refuses_a_wrong_pin(world, monkeypatch, key):
    c = _swap_pin(world, monkeypatch, "words", key, "0" * 64)
    missing = sorted(set(world["bundle"]["vocabulary"]) - set(world["bundle"]["words"]))
    with pytest.raises(SystemExit, match="configured" if key != "scorer_labels_sha256" else "labels"):
        rc.generate_entries(missing[:1], world["bundle"], c, world["rstore"], world["tmp"] / "pinwork")


def test_generation_refuses_another_scorer_checkpoint_or_other_gains(world, monkeypatch):
    import validate_sign_recognizer as vsr
    missing = sorted(set(world["bundle"]["vocabulary"]) - set(world["bundle"]["words"]))[:1]
    monkeypatch.setattr(vsr, "load_model", lambda store, run, device: (None, LABELS, {"checkpoint_key": "other.pt"}))
    with pytest.raises(SystemExit, match="best checkpoint"):
        rc.generate_entries(missing, world["bundle"], world["config"], world["rstore"], world["tmp"] / "w1")
    gains_key = world["config"]["words"]["decoder_gains_key"]
    payload = json.loads(world["store"].get(gains_key))
    other = json.dumps(dict(payload, gains={k: v + .5 for k, v in payload["gains"].items()})).encode()
    world["store"].put("g/other.json", other)
    c = copy.deepcopy(world["config"])
    c["words"].update(decoder_gains_key="g/other.json", decoder_gains_sha256=hashlib.sha256(other).hexdigest())
    with pytest.raises(SystemExit, match="applied gains"):
        rc.generate_entries(missing, world["bundle"], c, world["rstore"], world["tmp"] / "w2")


def test_bundle_build_and_load_recheck_the_stage2_and_duration_pins(world):
    import round15_stage2_fit as fit
    fs = fit.agc._store(f"dir:{world['tmp'] / 'store'}")
    for change in (lambda c: c["duration_model"].update(slope=.6), lambda c: c["duration_model"].update(records=19),
                   lambda c: c["words"].update(decoder_gains_sha256="0" * 64),
                   lambda c: c["words"].update(scorer_run_sha256="0" * 64)):
        c = copy.deepcopy(world["config"])
        change(c)
        with pytest.raises(SystemExit):
            rc.build_bundle(world["rstore"], c, "x", fit_store=fs)
    for field, value, message in (("stage2_model", None, "stage-2"), ("duration_model", None, "duration")):
        b = copy.deepcopy(world["bundle"])
        if field == "stage2_model":                            # a self-consistent model, but not the configured one
            from signtranslator.generation import compositional_grammar as cg
            body = {k: v for k, v in b["stage2_model"].items() if k != "sha256"}
            body["timing"] = dict(body["timing"], gap=body["timing"]["gap"] + .01)
            b["stage2_model"] = dict(body, sha256=cg.model_sha256(body))
        else:
            b["duration_model"] = dict(b["duration_model"], slope=b["duration_model"]["slope"] + .1)
        b["sha256"] = rc.bundle_body_sha256(b)
        path = world["tmp"] / f"b-{field}.json"
        path.write_text(json.dumps(b))
        with pytest.raises(SystemExit, match=message):
            rc.load_bundle(path, world["config"])


def test_the_local_word_cache_key_follows_samples_code_and_gains():
    c = official()
    base = rc.generation_key(rc.generation_recipe(c, "cpu", code_digest="a" * 64))
    assert base == rc.generation_key(rc.generation_recipe(copy.deepcopy(c), "cpu", code_digest="a" * 64))
    assert base != rc.generation_key(rc.generation_recipe(c, "cpu", code_digest="b" * 64))
    for section, key, value in (("words", "samples", 8), ("words", "decoder_gains_sha256", "1" * 64),
                                ("words", "decoder_gains", False), ("words", "guidance", 2.),
                                ("words", "scorer_labels_sha256", "2" * 64), ("vocabulary", "mix_sha256", "3" * 64)):
        other = copy.deepcopy(c)
        other[section][key] = value
        assert rc.generation_key(rc.generation_recipe(other, "cpu", code_digest="a" * 64)) != base, key
    assert rc.generation_key(rc.generation_recipe(c, "cuda", code_digest="a" * 64)) != base


def _old_entry_loop(sample, post, recogniser, index, e, label, seconds, seeds, *, guidance, temperature, device):
    """main 1371c6e's per-entry loop of round20_word_cache.run, verbatim but for its arguments: the golden reference."""
    import torch
    from signtranslator.generation.motion_rvq import generate_rvq_motion
    from signtranslator.generation.rerank import word_pmi
    from signtranslator.pose.resample import resample_motion
    from evaluate_text_to_motion import at_rate
    import validate_sign_recognizer as vsr
    FPS = 24.
    states, probs, logps, ranks, pmis = [], [], [], [], []
    for s in seeds:
        raw, codes = generate_rvq_motion(sample.prior, sample.tokenizer, [e], fps=FPS, durations=[seconds],
                                         guidance=guidance, temperature=temperature, seed=s,
                                         return_codes=True)
        state = post(resample_motion(raw[0], FPS))
        states.append(state)
        if label:
            logits = vsr.logits_of(recogniser, [at_rate(state, FPS)], device)[0].double()
            lp = torch.log_softmax(logits, 0)
            logps.append(float(lp[index[label]]))
            probs.append(round(float(lp[index[label]].exp()), 6))
            ranks.append(int((lp > lp[index[label]]).sum()) + 1)
        else:
            pmis.append(word_pmi(sample.prior, e, codes[0], seconds)["pmi_per_code"])
    return states, probs, logps, ranks, pmis


def test_the_refactored_cache_shard_equals_the_old_loop(world, tmp_path):
    """Golden: a cache shard from today's run() (non-default guidance and temperatures) against 1371c6e's loop."""
    from evaluate_text_to_motion import load_generator
    from exposure_diagnostic import make_post
    from round20_lib import entry_label, entry_seed
    from scripts.round20_word_cache import main as cache_main
    from signtranslator.generation.rerank import rerank_seeds
    import validate_sign_recognizer as vsr
    store = world["store"]
    temps = "body=0.9,left_hand=1.3,right_hand=0.8,face=1.2"
    sha = world["config"]["vocabulary"]["mix_sha256"]
    d20_sha = hashlib.sha256(store.get("sets/d20.json")).hexdigest()
    assert cache_main(["run", "--store", f"dir:{world['tmp'] / 'store'}", "--prefix", "cache/g", "--mix-key", "mix.json",
                       "--mix-sha256", sha, "--sentences-key", "sets/d20.json", "--sentences-sha256", d20_sha, "--clips", "4",
                       "--checkpoint-key", "prior.pt", "--samples", "3", "--choose", "1,3", "--guidance", "2.25",
                       "--part-temperature", temps, "--device", "cpu"]) == 0
    shard = json.loads(store.get("cache/g/shard-0-of-1.json"))
    temperature = {k: float(v) for k, v in (x.split("=") for x in temps.split(","))}
    _, _, sample = load_generator(store, "prior.pt", sha, "cpu", temperature=temperature)
    post = make_post(sample.decoder_gains)
    recogniser, labels, _ = vsr.load_model(store, "sign-recognizer-v3d", "cpu")
    index = {g: k for k, g in enumerate(labels)}
    assert shard["entries"] and any(r["label"] for r in shard["entries"]) and any(not r["label"] for r in shard["entries"])
    for row in shard["entries"]:
        e = row["entry"]
        seeds = rerank_seeds(entry_seed(e), 3)
        states, probs, logps, ranks, pmis = _old_entry_loop(sample, post, recogniser, index, e, entry_label(e, labels),
                                                            row["seconds"], seeds, guidance=2.25, temperature=temperature,
                                                            device="cpu")
        assert row["seeds"] == seeds and row["probabilities"] == probs and row["log_probabilities"] == logps
        assert row["ranks"] == ranks and row["scores"] == (logps if row["label"] else pmis)
        for n, pick in row["chosen"].items():
            assert states[pick["index"]].save(tmp_path / f"{row['entry']}-{n}.npz") == pick["state_sha256"]


def test_verify_passes_on_the_export_and_fails_on_a_tampered_state(world, monkeypatch):
    sha = hashlib.sha256(world["store"].get("x/p/index.json")).hexdigest()
    monkeypatch.setattr(rc, "EXPORT_INDEX", ("x/p/index.json", sha))
    args = ["verify", "--count", "10", *world["common"]]
    out = rc.verify(rc.parse_args(args))
    n = sum(not r["empty"] for r in world["exported"]["states"])
    assert out == dict(checked=n, same_words=n, same_frames=n, same_sha256=n)
    tampered = copy.deepcopy(world["exported"])
    row = next(r for r in tampered["states"] if not r["empty"])
    row["state_sha256"] = "0" * 64
    data = json.dumps(tampered).encode()
    world["store"].put("x/t/index.json", data)
    monkeypatch.setattr(rc, "EXPORT_INDEX", ("x/t/index.json", hashlib.sha256(data).hexdigest()))
    with pytest.raises(SystemExit, match="differ"):
        rc.verify(rc.parse_args(args))
    words = copy.deepcopy(world["exported"])                  # a row whose words differ is a failure, not a skip
    row = next(r for r in words["states"] if not r["empty"])
    row["words"] = row["words"][:-1] + [dict(row["words"][-1], word="zebra")]
    data = json.dumps(words).encode()
    world["store"].put("x/w/index.json", data)
    monkeypatch.setattr(rc, "EXPORT_INDEX", ("x/w/index.json", hashlib.sha256(data).hexdigest()))
    with pytest.raises(SystemExit, match="differ"):
        rc.verify(rc.parse_args(args))


def test_select_excludes_rater_draw_texts_and_the_readme_rows(tmp_path, monkeypatch):
    import scripts.rc0_demo as demo
    from signtranslator.data.text_motion_dataset import DirectoryStore
    store = DirectoryStore(tmp_path)
    words = "cut onion salt heat knife half now".split()
    rows = [dict(sign=f"s{k}", text=f"Cut the {words[k % 7]} and salt it now please {k}", signer_component="c01")
            for k in range(12)]
    rows.append(dict(sign="dup", text=rows[0]["text"].upper() + "!", signer_component="c03"))  # a draw text, another clip
    d20 = put(store, "d20.json", dict(records=rows))
    export = put(store, "exp.json", dict(sentence_set=dict(sha256=d20["sha256"]),
                                         states=[dict(sign="s0", text=rows[0]["text"]), dict(sign="s1", text=rows[1]["text"])]))
    readme = put(store, "readme.json", dict(states=[dict(sign="s2", text=rows[2]["text"])]))
    monkeypatch.setattr(demo, "D20", (d20["key"], d20["sha256"]))
    monkeypatch.setattr(demo, "README_DEMO", (readme["key"], readme["sha256"]))
    monkeypatch.setattr(demo, "DRAW_ROWS", 2)
    import rc_translate                                      # the module rc0_demo imports by its top-level name
    monkeypatch.setattr(rc_translate, "EXPORT_INDEX", (export["key"], export["sha256"]))
    monkeypatch.setattr(demo, "PICK", 9)                      # every eligible row: s3 .. s11
    monkeypatch.setattr(demo, "TOKENS", (4, 12))
    bundle = dict(vocabulary={w: 1. for w in words})
    got = demo.select(store, bundle)
    signs = {r["sign"] for r in got["sentences"] if r["sign"]}
    assert got["rule"]["eligible"] == 9 and signs == {f"s{k}" for k in range(3, 12)}
    assert "dup" not in signs and "s2" not in signs and got["rule"]["excluded_readme"] == ["s2"]
    monkeypatch.setattr(demo, "README_DEMO", (readme["key"], "0" * 64))
    with pytest.raises(SystemExit, match="pinned"):
        demo.select(store, bundle)


# ---- second review: the renderer is pinned by its own code, its settings and Blender --------------------------------

def _copy_avatar_code(dest: Path, extra=("scripts/rc_translate.py", "signtranslator/generation/compositional.py")) -> None:
    import shutil
    for f in rc.avatar_code_files(ROOT) + [ROOT / e for e in extra]:
        target = dest / f.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)


def test_the_avatar_code_digest_moves_with_the_renderer_only(tmp_path):
    _copy_avatar_code(tmp_path)
    base = rc.avatar_code_digest(tmp_path)
    assert base == rc.avatar_code_digest(ROOT) == official()["avatar"]["code_digest"]
    for unrelated in ("scripts/rc_translate.py", "signtranslator/generation/compositional.py"):
        with open(tmp_path / unrelated, "a") as f:
            f.write("\n# unrelated change\n")
        assert rc.avatar_code_digest(tmp_path) == base, unrelated
    covered = ["scripts/render_avatar.py", "signtranslator/avatar_render/collision.py", "signtranslator/pose/rotations.py",
               "signtranslator/generation/stream_render.py"]
    assert {str(f.relative_to(ROOT)) for f in rc.avatar_code_files(ROOT)} >= set(covered)
    for k, renderer in enumerate(covered):
        with open(tmp_path / renderer, "a") as f:
            f.write(f"\n# renderer change {k}\n")
        changed = rc.avatar_code_digest(tmp_path)
        assert changed != base, renderer
        base = changed
    (tmp_path / "signtranslator/avatar_render/new_module.py").write_text("X = 1\n")   # a new renderer file counts too
    assert rc.avatar_code_digest(tmp_path) != base


@pytest.mark.parametrize("field, value, message", [
    ("code_digest", "0" * 64, "renderer's code"),
    ("blender_version", "Blender 0.0.0 | build hash: 000000000000", "Blender here"),      # N7
    ("render_settings_sha256", "0" * 64, "render settings"),                             # N8
])
def test_check_avatar_refuses_another_renderer(world, field, value, message):
    assert rc.check_avatar(world["config"], BLENDER)["avatar_code_digest"] == world["config"]["avatar"]["code_digest"]
    c = copy.deepcopy(world["config"])
    c["avatar"][field] = value
    with pytest.raises(SystemExit, match=message):
        rc.check_avatar(c, BLENDER)


def test_a_renderer_change_refuses_before_writing_anything(world, monkeypatch, tmp_path):
    import scripts.rc_translate as rct
    monkeypatch.setattr(rct, "avatar_code_digest", lambda root=ROOT: "1" * 64)
    src = tmp_path / "s.npz"
    from tests.test_generation_signing_space import signer_state
    sha = signer_state(2, frames=6).save(src)
    video = tmp_path / "v.mp4"
    with pytest.raises(SystemExit, match="renderer's code"):
        rc.main(["translate", "--from-state", str(src), "--sha256", sha, "--out", str(video), *world["common"]])
    assert not video.exists() and not video.with_suffix(".json").exists() and not video.with_suffix(".state.npz").exists()


@pytest.mark.skipif(not BLENDER.exists(), reason="local Blender is not installed")
def test_settings_that_change_during_the_render_are_refused(world, monkeypatch, tmp_path):
    """The full settings hash read before the render must equal the one the render recorded."""
    import render_avatar as ra
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    from signtranslator.avatar_render.retarget_check import raised_arm_points, state_from_points
    rig = load_makehuman_rig(ROOT / "Sign Translator Stage Documentation/evidence/w1-w2-2026-09-26/source-intake" / "makehuman")
    pts, visible, hands = raised_arm_points(rig, "Left", frames=3)
    src = tmp_path / "posable.npz"
    sha = state_from_points(np.arange(3) / 24., pts, visible, hands, sample_id="rc-settings").save(src)
    monkeypatch.setattr(ra, "settings_sha256", lambda *a, **k: "2" * 64)   # what this process reads before the render
    video = tmp_path / "v.mp4"
    with pytest.raises(SystemExit, match="renderer changed"):
        rc.main(["translate", "--from-state", str(src), "--sha256", sha, "--out", str(video), "--nice", "0", *world["common"]])
    assert not video.exists()


# ---- third review: the avatar digest covers the renderer's transitive import closure -----------------------------

def test_the_frozen_avatar_imports_are_the_recomputed_closure():
    closure = rc.avatar_import_closure()
    assert rc.AVATAR_IMPORTS == closure, (sorted(set(closure) - set(rc.AVATAR_IMPORTS)), sorted(set(rc.AVATAR_IMPORTS) - set(closure)))
    assert "signtranslator/data_engineering/landmark_kinematics.py" in closure       # reached only transitively
    assert "scripts/train_text_to_motion.py" not in closure                          # the store path, excluded
    assert not any(f.endswith("__init__.py") for f in closure)
    assert {"scripts/rc_translate.py", "signtranslator/generation/compositional.py"}.isdisjoint(closure)


def test_the_closure_follows_function_level_imports_and_re_exports(tmp_path):
    """A synthetic repo: an import inside a function is followed; ``from pkg import name`` goes to the module that defines
    the name, not to the package's other imports; the store path is neither pinned nor followed."""
    files = {
        "scripts/render_avatar.py": "def f():\n    from signtranslator.pkg import helper\n    import train_text_to_motion\n",
        "signtranslator/avatar_render/__init__.py": "",
        "signtranslator/avatar_render/a.py": "from ..pkg.deep import thing\n",
        "signtranslator/pkg/__init__.py": "from .helpers import helper\nfrom .unrelated import other\n",
        "signtranslator/pkg/helpers.py": "from signtranslator.pkg import deep\n",
        "signtranslator/pkg/deep.py": "thing = 1\n",
        "signtranslator/pkg/unrelated.py": "other = 2\n",
        "scripts/train_text_to_motion.py": "import store_only\n",
        "scripts/store_only.py": "",
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    assert rc.avatar_import_closure(tmp_path) == ("scripts/render_avatar.py", "signtranslator/avatar_render/a.py",
                                                  "signtranslator/pkg/deep.py", "signtranslator/pkg/helpers.py")


def test_a_transitive_renderer_change_moves_the_digest_and_unrelated_code_does_not(tmp_path):
    _copy_avatar_code(tmp_path)
    base = rc.avatar_code_digest(tmp_path)
    for unrelated in ("scripts/rc_translate.py", "signtranslator/generation/compositional.py"):
        with open(tmp_path / unrelated, "a") as f:
            f.write("\n# unrelated\n")
        assert rc.avatar_code_digest(tmp_path) == base, unrelated
    path = tmp_path / "signtranslator/data_engineering/landmark_kinematics.py"
    text = path.read_text()
    assert "def frame_from_axes" in text
    path.write_text(text.replace("def frame_from_axes", "def frame_from_axes_changed", 1) + "\nframe_from_axes = frame_from_axes_changed\n")
    assert rc.avatar_code_digest(tmp_path) != base
