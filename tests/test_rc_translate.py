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
    assert Path(args.config) == OFFICIAL and rc.parse_args(["verify"]).count == 20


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
    store, sha, s1, oracle, argv = stage2_store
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
    c = official()
    c["vocabulary"].update(mix_key="mix.json", mix_sha256=sha, corpora=s["corpora"])
    c["stage2_model_sha256"] = model["sha256"]
    c["duration_model"] = dict(intercept=duration["intercept"], slope=duration["slope"], records=duration["records"])
    c["words"].update(generator_checkpoint_key="prior.pt", generator_checkpoint_sha256=hashlib.sha256(store.get("prior.pt")).hexdigest(),
                      generator_mix_sha256=s["generator_mix_sha256"], samples=3, best_of=3, scorer_checkpoint_key="r.pt",
                      scorer_checkpoint_sha256=hashlib.sha256(b"recogniser weights").hexdigest(),
                      caches=[dict(key="cache/w/index.json", sha256=info["cache_sha"])])
    c["avatar"]["resolution"] = 96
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
    import torch
    import validate_sign_recognizer as vsr
    import scripts.round20_word_cache as cw
    missing = sorted(set(world["bundle"]["vocabulary"]) - set(world["bundle"]["words"]))
    assert missing, "the fixture's vocabulary is all cached"
    word = missing[0]
    out = world["tmp"] / "gen" / "a.state.npz"
    with pytest.raises(SystemExit, match="no stored generation"):
        rc.main(["translate", word, "--no-render", "--state-out", str(out), "--missing", "fail", *world["common"]])
    labels = ["CUT", "ONION", "SALT", "STIR", "KNIFE", "HEAT", "HALF", "NOW", word.upper()]
    monkeypatch.setattr(vsr, "load_model", lambda store, run, device: (None, labels, {"checkpoint_key": "r.pt"}))
    monkeypatch.setattr(vsr, "logits_of", lambda model, states, device, batch=64: torch.stack(
        [torch.tensor([float(np.abs(s.channels["right_hand"].values).mean()) * (k + 1) for k in range(len(labels))])
         for s in states]))
    assert rc.main(["translate", word, "--no-render", "--state-out", str(out), *world["common"]]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    (row,) = rec["words"]
    assert row["entry"] == word and row["source"] == "generated_here" and row["cache"] == "generated here (cpu)"
    assert row["scorer"] == "recogniser" and row["label"] == word.upper() and 0 <= row["index"] < 3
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
    c["name"] = "rc-test-consensus"
    path = write(world["tmp"], c, "consensus.json")
    import round15_stage2_fit as fit
    config, sha = rc.load_config(path)
    bundle = rc.build_bundle(world["rstore"], config, sha, fit_store=fit.agc._store(f"dir:{world['tmp'] / 'store'}"))
    (world["tmp"] / "cb.json").write_text(json.dumps(bundle))
    common = [str(path) if a == str(world["path"]) else str(world["tmp"] / "cb.json") if a == str(world["bpath"]) else a
              for a in world["common"]]
    text = next(r["text"] for r in world["exported"]["states"] if not r["empty"])
    out = world["tmp"] / "cons" / "a.state.npz"
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), *common]) == 0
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
