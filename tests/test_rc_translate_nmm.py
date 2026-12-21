"""``rc_translate.py --nmm`` (reports/nmm_layer.md): off by default with every state and record field as before; when on,
the layer runs after composition in both branches and before the state is saved, the record and the output recipe name it,
the brow baseline file goes to the render and into the full settings hash the render must report, and ``--from-state``
is refused. Uses tests/test_rc_translate.py's synthetic world."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import scripts.rc_translate as rc
from tests.test_rc_translate import BLENDER, write, world  # noqa: F401  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401


def load(path: Path):
    from signtranslator.pose.multichannel import MultichannelMotion
    return MultichannelMotion.load(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def faced(monkeypatch):
    """Composition whose states carry a MediaPipe-style face (the synthetic store's word clips have none), so the brows
    can move and the baseline file is written."""
    from dataclasses import replace
    from signtranslator.pose.multichannel import CHANNELS, MotionChannel
    real = rc.compose
    names = ("_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "jawOpen")

    def compose(*a, **k):
        state, frame_plan, segments = real(*a, **k)
        T = len(state.timestamps)
        rng = np.random.default_rng(T)
        values = np.clip(.2 + rng.normal(0, .02, (T, len(names), 1)), 0, 1)
        v = np.ones((T, len(names)), bool)
        face = MotionChannel(values, v, v.copy(), v.astype(float), names, "mediapipe-face-blendshape-basis",
                             CHANNELS["face"][2], "test", "c" * 64, "c")
        return replace(state, channels=dict(state.channels, face=face)), frame_plan, segments
    monkeypatch.setattr(rc, "compose", compose)


def texts(world):
    """(plain, negated, question) texts with the same plan words, all stored in the world's caches."""
    plain = next(r["text"] for r in world["exported"]["states"] if not r["empty"]).rstrip(".!?")
    out = (plain + ".", "I don't " + plain[0].lower() + plain[1:] + ".", plain + "?")
    entries = [rc.plan_text(world["bundle"], t)["entries"] for t in out]
    assert entries[0] and entries[0] == entries[1] == entries[2]
    return out


def run(world, text, name, *extra):
    out = world["tmp"] / name / "s.state.npz"
    assert rc.main(["translate", text, "--no-render", "--state-out", str(out), "--missing", "fail", *extra,
                    *world["common"]]) == 0
    return out, json.loads(out.with_suffix(".json").read_text())


def test_the_option_is_off_by_default_and_refused_with_from_state(capsys):
    assert rc.parse_args(["Thank you.", "--out", "v.mp4"]).nmm is False
    assert rc.parse_args(["Thank you.", "--out", "v.mp4", "--nmm"]).nmm is True
    with pytest.raises(SystemExit):
        rc.parse_args(["translate", "--from-state", "s.npz", "--out", "v.mp4", "--nmm"])
    assert "not with --from-state" in capsys.readouterr().err


def test_without_the_option_nothing_changes(world):
    plain, negated, _ = texts(world)
    out, rec = run(world, negated, "off")
    assert not {"nmm", "output_recipe", "output_recipe_sha256", "warnings"} & set(rec) and "nmm" not in rec["timing_seconds"]
    assert not rc.baseline_path(out).exists() and "face_baseline_file" not in rec
    assert "nmm" not in world["exported"]["settings"]           # the default export index records no nmm key
    # the plain sentence's composition is the official export's, bit for bit (as before the layer existed)
    row = next(r for r in world["exported"]["states"] if not r["empty"])
    out2, rec2 = run(world, row["text"], "off2", "--sample-id", row["sample_id"])
    assert rec2["state"]["sha256"] == row["state_sha256"]


def test_with_the_option_only_face_and_head_move_and_the_record_names_it(world, faced):
    _, negated, question = texts(world)
    base, rec0 = run(world, negated, "base")
    out, rec = run(world, negated, "neg", "--nmm")
    a, b = load(base), load(out)
    assert rec["state"]["sha256"] != rec0["state"]["sha256"] and rec["plan"] == rec0["plan"] and rec["words"] == rec0["words"]
    assert np.array_equal(a.timestamps, b.timestamps)
    for name in a.channels:
        same = np.array_equal(a.channels[name].values, b.channels[name].values)
        assert same == (name not in ("face", "head_rotation")), name
        for f in ("valid", "observed", "confidence"):
            assert np.array_equal(getattr(a.channels[name], f), getattr(b.channels[name], f))
    n = rec["nmm"]
    assert n["on"] and n["version"] == "nmm-layer-v2" and [m["marker"] for m in n["markers"]] == ["negation"]
    assert n["markers"][0]["words"] == rec["selection"]["entries"] and n["peak_yaw_deg"] > 1.
    f = rc.baseline_path(out)
    assert rec["face_baseline_file"]["path"] == str(f) and rec["face_baseline_file"]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    from signtranslator.grammar.nmm_layer import brow_baseline
    assert json.loads(f.read_text()) == brow_baseline(a) == rec["face_baseline_file"]["medians"]
    assert rec["output_recipe"] == rc.output_recipe(world["config"], True)
    assert rec["output_recipe_sha256"] == rc.canonical_sha256(rec["output_recipe"])
    assert rec["output_recipe"]["nmm"]["parameters_sha256"] == n["parameters_sha256"]
    assert any("--nmm" in w for w in rec["warnings"]) and "nmm" in rec["timing_seconds"]
    _, q = run(world, question, "q", "--nmm")
    assert [m["marker"] for m in q["nmm"]["markers"]] in (["wh"], ["yes_no"])
    out.unlink()
    out.with_suffix(".json").unlink()
    with pytest.raises(SystemExit, match="overwrite"):               # the baseline file is never overwritten either
        rc.main(["translate", negated, "--no-render", "--state-out", str(out), "--missing", "fail", "--nmm", *world["common"]])


def test_a_sentence_without_markers_gives_the_same_state_and_no_baseline_file(world):
    plain, _, _ = texts(world)
    _, off = run(world, plain, "p-off")
    out, on = run(world, plain, "p-on", "--nmm")
    assert on["state"]["sha256"] == off["state"]["sha256"] and on["nmm"]["markers"] == []
    assert not rc.baseline_path(out).exists() and "face_baseline_file" not in on


def test_without_brows_in_the_face_only_the_head_moves_and_no_baseline_file_is_written(world):
    _, negated, _ = texts(world)
    base, _ = run(world, negated, "nb")
    out, rec = run(world, negated, "nf", "--nmm")
    a, b = load(base), load(out)
    moved = {n for n in a.channels if not np.array_equal(a.channels[n].values, b.channels[n].values)}
    assert moved == {"head_rotation"} and rec["nmm"]["markers"] and "face_baseline_file" not in rec
    assert not rc.baseline_path(out).exists()


def test_the_consensus_branch_draws_the_markers_too(world):
    c = copy.deepcopy(world["config"])
    c["draw_consensus"] = dict(draws=[c["words"]["caches"]] * 3)
    c.update(name="rc-test-consensus", status="candidate")
    path = write(world["tmp"], c, "consensus.json")
    import round15_stage2_fit as fit
    config, sha = rc.load_config(path, allow_candidate=True)
    bundle = rc.build_bundle(world["rstore"], config, sha, fit_store=fit.agc._store(f"dir:{world['tmp'] / 'store'}"))
    (world["tmp"] / "cb.json").write_text(json.dumps(bundle))
    common = [str(path) if a == str(world["path"]) else str(world["tmp"] / "cb.json") if a == str(world["bpath"]) else a
              for a in world["common"]]
    _, negated, _ = texts(world)
    out = world["tmp"] / "cons" / "a.state.npz"
    assert rc.main(["translate", negated, "--no-render", "--state-out", str(out), "--allow-candidate", "--nmm", *common]) == 0
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["draw_consensus"]["pick"] == 0 and [m["marker"] for m in rec["nmm"]["markers"]] == ["negation"]
    assert rec["output_recipe"]["config_sha256"] == rc.canonical_sha256(config)


@pytest.mark.skipif(not BLENDER.exists(), reason="local Blender is not installed (the avatar check reads its version)")
@pytest.mark.parametrize("nmm", [False, True])
def test_the_render_gets_the_baseline_file_and_the_settings_check_passes(world, monkeypatch, faced, nmm):
    """The render step with a stand-in renderer that reports the full settings hash render_avatar.py's main would compute
    for the options it was given (``render_options_for``); rc's check before the render must expect the same hash."""
    import render_avatar as ra
    calls = []

    def fake_render(state_path, sha, out_dir, *, resolution, blender, nice=10, face_baseline_file=None):
        calls.append(face_baseline_file)
        baseline = hashlib.sha256(Path(face_baseline_file).read_bytes()).hexdigest() if face_baseline_file else None
        out_dir.mkdir(parents=True)
        (out_dir / "avatar.mp4").write_bytes(b"video")
        return dict(render_settings_sha256=ra.settings_sha256(resolution, blender=blender,
                                                              options=ra.render_options_for(face_baseline_file_sha256=baseline)))
    monkeypatch.setattr(rc, "render", fake_render)
    monkeypatch.setattr(rc, "render_summary", lambda v: dict(render_settings_sha256=v["render_settings_sha256"]))
    _, negated, _ = texts(world)
    video = world["tmp"] / f"r{int(nmm)}" / "v.mp4"
    argv = ["translate", negated, "--out", str(video), "--missing", "fail", *(["--nmm"] if nmm else []), *world["common"]]
    assert rc.main(argv) == 0
    rec = json.loads(video.with_suffix(".json").read_text())
    default = rc.full_render_settings_sha256(96, BLENDER)
    if nmm:
        f = rc.baseline_path(video.with_suffix(".state.npz"))
        assert calls == [f] and rec["avatar_check"]["render_settings_sha256"] != default
        assert rec["avatar_check"]["render_settings_sha256"] == rc.full_render_settings_sha256(
            96, BLENDER, rec["face_baseline_file"]["sha256"])
    else:
        assert calls == [None] and rec["avatar_check"]["render_settings_sha256"] == default
    assert rec["video"]["render_settings_sha256"] == rec["avatar_check"]["render_settings_sha256"]


def test_render_avatar_builds_the_options_rc_expects():
    import render_avatar as ra
    assert ra.render_options_for() == ra.DEFAULT_OPTIONS
    assert ra.render_options_for(face_baseline_file_sha256="a" * 64) == dict(ra.DEFAULT_OPTIONS, face_baseline_file_sha256="a" * 64)


@pytest.mark.skipif(not BLENDER.exists(), reason="local Blender is not installed (the avatar check reads its version)")
def test_an_explicit_own_baseline_gives_both_arms_one_file_and_one_settings_hash(world, monkeypatch, faced):
    """Arm A (layer off, --explicit-face-baseline) and arm B (--nmm) of the same sentence render with byte-identical
    baseline files and the same full settings hash; arm A's state is the default state, and its file draws the default."""
    import render_avatar as ra
    from signtranslator.avatar_render.retarget import face_weights
    seen = []

    def fake_render(state_path, sha, out_dir, *, resolution, blender, nice=10, face_baseline_file=None):
        seen.append(face_baseline_file)
        out_dir.mkdir(parents=True)
        (out_dir / "avatar.mp4").write_bytes(b"video")
        b = hashlib.sha256(Path(face_baseline_file).read_bytes()).hexdigest() if face_baseline_file else None
        return dict(render_settings_sha256=ra.settings_sha256(resolution, blender=blender,
                                                              options=ra.render_options_for(face_baseline_file_sha256=b)))
    monkeypatch.setattr(rc, "render", fake_render)
    monkeypatch.setattr(rc, "render_summary", lambda v: dict(render_settings_sha256=v["render_settings_sha256"]))
    _, negated, _ = texts(world)
    recs = {}
    for arm, extra in (("a", ["--explicit-face-baseline"]), ("b", ["--nmm"]), ("plain", [])):
        video = world["tmp"] / arm / "v.mp4"
        assert rc.main(["translate", negated, "--out", str(video), "--missing", "fail", *extra, *world["common"]]) == 0
        recs[arm] = json.loads(video.with_suffix(".json").read_text())
    a, b, plain = recs["a"], recs["b"], recs["plain"]
    assert a["face_baseline_file"]["sha256"] == b["face_baseline_file"]["sha256"]
    assert a["avatar_check"]["render_settings_sha256"] == b["avatar_check"]["render_settings_sha256"] \
        == a["video"]["render_settings_sha256"] == b["video"]["render_settings_sha256"]
    assert a["state"]["sha256"] == plain["state"]["sha256"] and "nmm" not in a and "face_baseline_file" not in plain
    assert seen[2] is None and seen[0] is not None
    state = load(Path(a["state"]["path"]))
    w0, _ = face_weights(state)
    w1, _ = face_weights(state, fixed_medians=a["face_baseline_file"]["medians"])
    assert all(np.array_equal(w0[u], w1[u]) for u in w0)           # the own baseline draws exactly the default
