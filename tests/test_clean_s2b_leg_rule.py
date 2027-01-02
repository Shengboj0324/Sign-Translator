"""Clean retrain stage 2b, PT-L1 and PT-L4 (reports/clean_retrain_s2b_pretest_bars.md): recogniser v2's leg rule
(signtranslator/eval/v2_leg_rule.py) is exactly the rule, changes no reading but v2's, is wired into both arms of the
stage-2b read and the exposure wrapper, and never reaches the avatar.

Mutation runs (scripts/clean_s2b_mutants.py) load a mutated module through V2_LEG_RULE_UNDER_TEST or
CLEAN_PRIOR_S2B_READ_UNDER_TEST."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts" / "wrist_comp", ROOT / "scripts" / "transitions", ROOT / "scripts", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name: str, env: str, default: Path):
    path = Path(os.environ.get(env) or default)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


L = _load("signtranslator.eval.v2_leg_rule", "V2_LEG_RULE_UNDER_TEST", ROOT / "signtranslator/eval/v2_leg_rule.py")
import signtranslator.eval as _eval_pkg  # noqa: E402
_eval_pkg.v2_leg_rule = L
B = _load("clean_prior_s2b_read", "CLEAN_PRIOR_S2B_READ_UNDER_TEST", ROOT / "scripts/clean_prior_s2b_read.py")
XB = _load("clean_prior_s2b_exposure", "CLEAN_PRIOR_S2B_EXPOSURE_UNDER_TEST", ROOT / "scripts/clean_prior_s2b_exposure.py")
CB = _load("clean_prior_s2b_checks", "CLEAN_PRIOR_S2B_CHECKS_UNDER_TEST", ROOT / "scripts/clean_prior_s2b_checks.py")

from signtranslator.data.multichannel import collate_multichannel  # noqa: E402
from signtranslator.generation.canonical_state import channel_bindings_from_state  # noqa: E402
from signtranslator.generation.sign_recognizer import SignRecognizer, SignRecognizerConfig  # noqa: E402
from signtranslator.generation.text_to_motion import TextToMotionConfig, diffusion_layout, diffusion_targets  # noqa: E402
from tests.test_generation_signing_space import signer_state  # noqa: E402

TRAINED = ("body", "left_hand", "right_hand", "head_rotation", "face", "blink")
MAIN_S2 = "5a96367"


INTAKE = ROOT / "Sign Translator Stage Documentation" / "evidence/w1-w2-2026-09-26/source-intake"


def _base_state(frames: int):
    """A canonical state from the project's own adapter (the pinned MakeHuman rig's rest landmarks): the generator's
    channel layout, conventions and frames."""
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    from signtranslator.avatar_render.retarget import rest_landmarks
    from signtranslator.avatar_render.retarget_check import state_from_points
    if not (INTAKE / "makehuman").exists():
        pytest.skip("the pinned MakeHuman intake is not in this checkout")
    world, visible, hands = rest_landmarks(load_makehuman_rig(INTAKE / "makehuman"))
    rep = lambda a: np.repeat(a, frames, 0)                                                  # noqa: E731
    return state_from_points(np.arange(frames) / 24., rep(world), rep(visible), {k: (rep(p), rep(f)) for k, (p, f) in hands.items()})


def generated_state(seed: int = 0, frames: int = 40):
    """A generator-layout state: body (legs included) and hands valid with moving, arbitrary rotations, head rotation,
    face coefficients and both blinks valid, as a generator decodes every element."""
    st = _base_state(frames)
    moving = signer_state(seed, frames=frames)
    rng = np.random.default_rng(100 + seed)
    ch = dict(st.channels)
    for name in ("body", "left_hand", "right_hand"):
        assert ch[name].labels == moving.channels[name].labels
        ch[name] = replace(ch[name], values=moving.channels[name].values.copy())
    one = np.ones((frames, 1), bool)
    head = np.tile([1., 0., 0., 0., 1., 0.], (frames, 1, 1))
    ch["head_rotation"] = replace(ch["head_rotation"], values=head, valid=one, confidence=one.astype(float),
                                  labels=("head",), coordinate_frame="mediapipe-face-geometry-camera-v1", inference_method="estimate")
    for name, n in (("face", 10), ("blink", 2)):
        ok = np.ones((frames, n), bool)
        ch[name] = replace(ch[name], values=rng.uniform(0, 1, (frames, n, 1)), valid=ok, observed=np.zeros_like(ok),
                           confidence=ok.astype(float), labels=tuple(f"{name}{i}" for i in range(n)),
                           coordinate_frame=ch["body"].coordinate_frame, inference_method="estimate")
    out = replace(st, channels=ch)
    out.validate() if hasattr(out, "validate") else None
    return out


def motion_config(state):
    return TextToMotionConfig(bindings=channel_bindings_from_state(state), trained_channels=TRAINED, d_model=32, heads=4,
                              text_layers=1, motion_layers=1, feedforward=64, dropout=0.)


def leg_columns(cfg, labels) -> list[int]:
    offset, out = 0, []
    for name, _, elements, width in diffusion_layout(cfg):
        per = width // elements
        if name == "body":
            for e, lab in enumerate(labels):
                if lab in L.LEG_ELEMENTS:
                    out += list(range(offset + e * per, offset + (e + 1) * per))
        offset += width
    return out


def snapshot(batch):
    return {n: {f: getattr(c, f).clone() for f in ("values", "valid", "observed", "confidence")} for n, c in batch.channels.items()} | \
        {"_frame_valid": {"f": batch.frame_valid.clone()}}


def same_snapshot(a, b) -> bool:
    return all(torch.equal(a[n][f], b[n][f]) for n in a for f in a[n])


# ---- PT-L1 item 1: the rule is exactly the rule ---------------------------------------------------------------------

def test_the_list_is_the_four_leg_joints_and_the_renderers():
    from signtranslator.avatar_render.retarget import LEG_JOINTS
    assert L.LEG_ELEMENTS == ("LeftThigh", "LeftShin", "RightThigh", "RightShin") == tuple(LEG_JOINTS)
    assert L.RULE_ID == "v2-leg-rule-v1" and L.RECOGNISER_RUN == "sign-recognizer-v2"


def test_v2_input_changes_only_in_the_leg_columns_which_read_neutral():
    states = [generated_state(s, frames=30 + 5 * s) for s in range(3)]          # unequal lengths: padding frames too
    cfg = motion_config(states[0])
    batch = collate_multichannel(states)
    before = snapshot(batch)
    ruled = L.apply_to_batch(batch)
    assert same_snapshot(before, snapshot(batch))                                   # the caller's batch is untouched
    x0, x1 = diffusion_targets(cfg, batch), diffusion_targets(cfg, ruled)
    cols = leg_columns(cfg, states[0].channels["body"].labels)
    assert len(cols) == 4 * 6
    other = np.setdiff1d(np.arange(x0.shape[-1]), cols)
    assert torch.equal(x0[..., other], x1[..., other])
    blank = collate_multichannel(states)
    for c in blank.channels.values():
        c.valid[:] = False
    neutral = diffusion_targets(cfg, blank)
    assert torch.equal(x1[..., cols], neutral[..., cols])
    assert not torch.equal(x0[..., cols], x1[..., cols])                           # the legs did differ from neutral
    assert torch.equal(ruled.frame_valid, batch.frame_valid)
    for name, c in batch.channels.items():
        r = ruled.channels[name]
        for f in ("values", "observed", "confidence"):
            assert torch.equal(getattr(c, f), getattr(r, f))
        if name != "body":
            assert torch.equal(c.valid, r.valid)
    idx = list(L.leg_indices(batch.channels["body"].layout.labels))
    keep = [i for i in range(len(batch.channels["body"].layout.labels)) if i not in idx]
    assert torch.equal(ruled.channels["body"].valid[..., keep], batch.channels["body"].valid[..., keep])
    assert not ruled.channels["body"].valid[..., idx].any()


def test_a_layout_without_the_legs_is_refused():
    with pytest.raises(ValueError, match="leg rule"):
        L.leg_indices(("Pelvis", "Chest", "LeftThigh", "LeftShin", "RightThigh"))


def test_the_wrapped_recogniser_equals_v2_on_the_neutralised_batch():
    torch.manual_seed(0)
    states = [generated_state(s) for s in range(2)]
    cfg = motion_config(states[0])
    model = SignRecognizer(SignRecognizerConfig(motion=cfg, classes=7, d_model=16, heads=2, layers=1, feedforward=32,
                                                dropout=0.)).eval()
    wrapped = L.LegRuleRecognizer(model).eval()
    batch = collate_multichannel(states)
    seen = []
    handle = model.motion_in.register_forward_hook(lambda m, i, o: seen.append(i[0].detach().clone()))
    with torch.no_grad():
        plain, ruled = model(batch), wrapped(batch)
        by_hand = model(L.apply_to_batch(batch))
    handle.remove()
    assert torch.equal(ruled, by_hand) and not torch.allclose(plain, ruled)
    cols = leg_columns(cfg, states[0].channels["body"].labels)
    other = np.setdiff1d(np.arange(seen[0].shape[-1]), cols)
    assert torch.equal(seen[0][..., other], seen[1][..., other])
    assert wrapped.config is model.config
    with pytest.raises(ValueError):
        L.LegRuleRecognizer(wrapped)


def test_apply_to_state_copies_and_marks_only_the_legs_invalid():
    st = generated_state(3)
    before = {n: (c.values.copy(), c.valid.copy()) for n, c in st.channels.items()}
    ruled = L.apply_to_state(st)
    idx = list(L.leg_indices(st.channels["body"].labels))
    keep = [i for i in range(12) if i not in idx]
    for n, c in st.channels.items():
        assert np.array_equal(c.values, before[n][0]) and np.array_equal(c.valid, before[n][1])
        if n != "body":
            assert ruled.channels[n] is c
    r, b = ruled.channels["body"], st.channels["body"]
    assert not r.valid[:, idx].any() and not r.observed[:, idx].any()
    assert not r.values[:, idx].any() and not r.confidence[:, idx].any()
    for f in ("values", "valid", "observed", "confidence"):
        assert np.array_equal(getattr(r, f)[:, keep], getattr(b, f)[:, keep])


# ---- PT-L1 item 2: every non-v2 reading is byte-identical -----------------------------------------------------------

def _readings(state) -> dict:
    from signtranslator.data.keypoints2d import features, from_state, normalise
    from signtranslator.eval import copy_share as CS
    from signtranslator.eval import nonmanual_activity as N
    import round15_compose_eval as CE
    points, valid = from_state(state)
    v1 = features(normalise(points, valid, y_down=False), valid)
    return dict(v1_points=np.asarray(points), v1_valid=np.asarray(valid), v1_features=np.asarray(v1),
                copy=CS.copy_features(state), wrist=json.dumps(CE.span_readings(state), sort_keys=True),
                nonmanual=json.dumps(N.state_activity(state, 24.), sort_keys=True))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v1_copy_wrist_and_face_blink_inputs_are_byte_identical_under_the_rule(seed):
    st = generated_state(seed, frames=48)
    a, b = _readings(st), _readings(L.apply_to_state(st))
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, k
            assert a[k].tobytes() == b[k].tobytes(), k
        else:
            assert a[k] == b[k], k
    assert np.isfinite(a["v1_features"]).any() and json.loads(a["nonmanual"])["face_rms"] is not None


# ---- PT-L1 item 3: both arms are wired -------------------------------------------------------------------------------

class _Dummy(torch.nn.Module):
    config = "dummy"

    def forward(self, motion):
        return torch.zeros(1)


@pytest.fixture
def fake_loader(monkeypatch):
    import validate_sign_recognizer as vsr
    calls = []

    def load_model(store, run, device):
        calls.append(run)
        return _Dummy(), ["A", "B"], {}
    monkeypatch.setattr(vsr, "load_model", load_model)
    return load_model


@pytest.fixture
def s2b():
    R = B.configure()
    yield R
    B.unconfigure()


def test_the_context_wraps_v2_only_and_restores(fake_loader):
    import validate_sign_recognizer as vsr
    assert not L.active()
    with L.leg_rule_v2():
        assert L.active()
        m, _, _ = vsr.load_model(None, "sign-recognizer-v2", "cpu")
        other, _, _ = vsr.load_model(None, "sign-recognizer-v3d", "cpu")
        from validate_sign_recognizer import load_model as late                 # exposure_diagnostic's import form
        m2, _, _ = late(None, "sign-recognizer-v2", "cpu")
        with pytest.raises(RuntimeError):
            with L.leg_rule_v2():
                pass
    assert isinstance(m, L.LegRuleRecognizer) and isinstance(m2, L.LegRuleRecognizer)
    assert isinstance(other, _Dummy) and not isinstance(other, L.LegRuleRecognizer)
    assert vsr.load_model is fake_loader and not L.active()


def test_every_v2_site_loads_through_the_patched_module_attribute():
    """The read's W1 (run_words), G2 (timed_vocab_read.read_subsets) and the exposure read load v2 by looking up
    ``validate_sign_recognizer.load_model`` at call time, so the context reaches them."""
    import clean_prior_s2_read as R
    import exposure_diagnostic as X
    import timed_vocab_read as TV
    words, subsets, expo = (inspect.getsource(f) for f in (R.run_words, TV.read_subsets, X.main))
    assert "import validate_sign_recognizer as vsr" in words and 'vsr.load_model(store, "sign-recognizer-v2"' in words
    assert "import validate_sign_recognizer as vsr" in subsets and 'vsr.load_model(store, "sign-recognizer-v2"' in subsets
    assert "from validate_sign_recognizer import load_model, logits_of" in expo and "load_model(store, args.recognizer_run" in expo
    assert "sws.window_predictions(recogniser" in subsets and "vsr.logits_of(recogniser" in words


@pytest.mark.parametrize("argv,arms", [
    (["words", "--arm", "C", "--c-key", "k", "--c-sha256", "s"], ["C"]),
    (["words", "--arm", "W"], ["W"]),
    (["sentences", "--draw", "341", "--c-key", "k", "--c-sha256", "s"], ["C", "W"]),
])
def test_the_s2b_read_runs_v2_phases_under_the_rule_for_both_arms(fake_loader, s2b, monkeypatch, argv, arms):
    import timed_vocab_read as TV
    import validate_sign_recognizer as vsr
    seen, maps = [], []
    original_maps = TV.stratum_maps
    monkeypatch.setattr(B, "sentence_next_map", lambda prefix: ([3, 0, 4, 1, 2], 5))

    def probe(args):
        for arm in arms:                              # sentences: one recogniser reads both arms (read_subsets)
            model, _, _ = vsr.load_model(None, "sign-recognizer-v2", "cpu")
            p = s2b.provenance(args)
            seen.append((arm, type(model).__name__, p["leg_rule"], p["g2_next"]))
            if argv[0] == "sentences":
                assert (p["g2_map_sha256"], p["g2_captions"]) == B.map_record([3, 0, 4, 1, 2], 5)
        maps.append(TV.stratum_maps(["natural"] * 5))
        return 0
    monkeypatch.setattr(s2b, "run_words", probe)
    monkeypatch.setattr(s2b, "run_sentences", probe)
    monkeypatch.setattr(s2b, "code_digest", lambda: "d")
    assert B.main(argv) == 0
    g2 = B.G2_NEXT if argv[0] == "sentences" else None
    assert seen == [(a, "LegRuleRecognizer", "v2-leg-rule-v1", g2) for a in arms]
    perm, nxt = maps[0]
    assert perm == original_maps(["natural"] * 5)[0] != [3, 0, 4, 1, 2]   # v1's derangement is stage 2's
    assert nxt == ([3, 0, 4, 1, 2] if argv[0] == "sentences" else original_maps(["natural"] * 5)[1])
    assert vsr.load_model is fake_loader and TV.stratum_maps is original_maps


def test_the_exposure_wrapper_reads_under_the_rule_and_writes_the_sidecar(fake_loader, monkeypatch):
    import clean_prior_s2_exposure as X2
    import signtranslator.data.text_motion_dataset as TMD
    puts, seen = {}, []

    class Store:
        def __init__(self, env):
            pass

        def put(self, key, payload):
            puts[key] = payload

        def get(self, key):
            return puts[key]

    def probe(argv):
        from validate_sign_recognizer import load_model
        seen.append(type(load_model(None, "sign-recognizer-v2", "cpu")[0]).__name__)
        Store(None).put(argv[argv.index("--output-key") + 1], json.dumps(dict(recognizer_run="sign-recognizer-v2")).encode())
        return 0
    monkeypatch.setattr(X2, "main", probe)
    monkeypatch.setattr(TMD, "R2Store", Store)
    assert XB.main(["--checkpoint-key", "k", "--gains", "body=1,left_hand=1,right_hand=1", "--output-key", "o.json"]) == 0
    assert seen == ["LegRuleRecognizer"]
    side = json.loads(puts["o.json.leg-rule.json"])
    module = hashlib.sha256((ROOT / "signtranslator/eval/v2_leg_rule.py").read_bytes()).hexdigest()
    assert side["rule_id"] == "v2-leg-rule-v1" and side["exposure_key"] == "o.json" and side["module_sha256"] == module
    payload, pin = puts["o.json"], CB.pinned()
    assert CB.leg_rule_ok(side, "o.json", payload, pin)
    assert not CB.leg_rule_ok(side, "other.json", payload, pin) and not CB.leg_rule_ok(None, "o.json", payload, pin)
    assert not CB.leg_rule_ok(dict(side, module_sha256="0" * 64), "o.json", payload, pin)
    rerun = json.dumps(dict(recognizer_run="sign-recognizer-v2", rerun=True)).encode()      # overwritten without the rule
    assert not CB.leg_rule_ok(side, "o.json", rerun, pin)
    other = json.dumps(dict(recognizer_run="sign-recognizer-v3d")).encode()
    assert not CB.leg_rule_ok(dict(side, exposure_sha256=hashlib.sha256(other).hexdigest()), "o.json", other, pin)
    stale = json.loads(json.dumps(pin))
    stale["source"]["10000"]["leg_rule"]["module_sha256"] = "1" * 64
    assert not CB.leg_rule_ok(side, "o.json", payload, stale)


def test_the_s2b_values_and_their_reversal(s2b):
    import clean_prior_s2_read as R
    assert s2b is R
    assert R.provenance(type("A", (), {})())["leg_rule"] is None                 # outside the context: not recorded
    assert R.PREFIX.endswith("round20/clean-prior-s2b") and R.PROBE == "clean-prior-s2b-read"
    assert R.RULE.name == "clean_retrain_stage2b_rule.md"
    assert R.S_DRAWS == tuple(range(341, 373)) and R.W_DRAWS == tuple(range(373, 389)) and len(R.S_DRAWS) == 32
    assert not set(R.S_DRAWS) & set(range(301, 341)) and not set(R.S_DRAWS) & set(R.W_DRAWS)
    assert R.C_KEY == "training-runs/tokens-rvq-clean-s2b-p0-f12/checkpoints/step-00021000.pt"
    assert R.L1_INIT == "training-runs/tokens-rvq-clean-s2b-p0-l11c/checkpoints/step-00020000.pt"
    assert set(B.EXTRA_CODE) <= set(R.CODE_FILES) and all((ROOT / f).exists() for f in R.CODE_FILES)
    B.unconfigure()
    assert R.PREFIX.endswith("round20/clean-prior-s2") and R.S_DRAWS == tuple(range(301, 325))
    assert "scripts/clean_prior_s2b_read.py" not in R.CODE_FILES and R.c_run_checks.__module__ == "clean_prior_s2_read"
    B.configure()


def test_c_run_checks_require_seed_1_on_both_legs(s2b):
    import clean_prior_s2_read as R
    runs = {}

    def run_json(seed, **extra):
        return dict(args=dict(seed=seed, steps=21000), manifest_sha256="m", release=dict(release_clean=True,
                    tokenizer=dict(sha256=R.TC_PRIME[1]), init=dict(key=R.L1_INIT)), **extra)

    class Store:
        def get(self, key):
            return json.dumps(runs[key]).encode()
    import clean_s2_refits as RF
    for s1, s2, ok in ((1, 1, True), (0, 1, False), (1, 0, False)):
        runs["training-runs/tokens-rvq-clean-s2b-p0-l11c/run.json"] = run_json(s1)
        runs["training-runs/tokens-rvq-clean-s2b-p0-f12/run.json"] = dict(run_json(s2), manifest_sha256=RF.CLEAN_MIX[1])
        out = R.c_run_checks(Store(), R.C_KEY)
        assert out["passes"] is ok, (s1, s2, out)


def test_pin_checks_require_the_rule_on_every_v2_output(s2b):
    import clean_prior_s2_read as R
    ent = dict(s_sha256=R.S_SHA256)
    shard = dict(leg_rule="v2-leg-rule-v1", gains={}, c_key="k", code_digest="d")
    meta = dict(leg_rule="v2-leg-rule-v1", gains={}, c_key="k", code_digest="d")
    refs = {a: dict(code_digest="d", c_key="k") for a in R.ARMS}
    ok = R.pin_checks(ent, [shard], refs, {"C": [meta], "W": [meta]}, smoke=True)
    assert ok["leg_rule"] is True
    bad = R.pin_checks(ent, [shard], refs, {"C": [meta], "W": [dict(meta, leg_rule=None)]}, smoke=True)
    assert bad["leg_rule"] is False
    bad = R.pin_checks(ent, [dict(shard, leg_rule=None)], refs, {"C": [meta], "W": [meta]}, smoke=True)
    assert bad["leg_rule"] is False


def test_g2_captions_and_their_next_map():
    sents = [dict(text="I LIKE coffee", empty=False), dict(text="", empty=True), dict(text="zzz qqq", empty=False),
             dict(text="you go home", empty=False), dict(text="HELP me", empty=False)]
    labels = {"LIKE", "YOU", "GO", "HELP"}
    elig = B.g2_captions(sents, labels)
    assert elig == [0, 3, 4]
    assert B.next_map(5, elig) == [3, 1, 2, 4, 0]


def _shard(rows):
    return dict(rows=rows, g2_next=B.G2_NEXT)


def test_own_minus_next_feeds_g2_and_nothing_else(s2b):
    import clean_prior_s2_read as R
    rng = np.random.default_rng(0)
    shards = []
    for d in range(4):
        rows = []
        for i in range(12):
            arm = lambda: dict(own=float(rng.normal(-3, .1)), blank_own=-3.2, deranged=-3.5, recall=float(rng.uniform(.3, .8)),  # noqa: E731
                               recall_mismatched=float(rng.uniform(0, .2)), hypothesis="a b", frames=40,
                               wrist={"raw": {"pooled": 1.2, "left": 1.2, "right": 1.2}, "3hz": {"pooled": 1., "left": 1., "right": 1.}})
            rows.append(dict(i=i, video=f"v{i // 2}", empty=False, text="a b", C=arm(), W=arm()))
        shards.append(_shard(rows))
    before = json.dumps(shards, sort_keys=True)
    got = R.sentence_conditions(shards)
    assert json.dumps(shards, sort_keys=True) == before                    # the stored shards are not changed
    manual = json.loads(before)
    for sh in manual:
        for r in sh["rows"]:
            for a in ("C", "W"):
                r[a]["recall"] = r[a]["recall"] - r[a]["recall_mismatched"]
    want = B._saved["sentence_conditions"](manual)
    assert got["G2"] == want["G2"] and got["G2_metric"].startswith("own recall minus next")
    plain = B._saved["sentence_conditions"](json.loads(before))
    assert got["G2"] != plain["G2"]
    for k in ("P", "A", "G3_own", "G3_paired", "WA", "missing"):
        assert got[k] == plain[k], k
    none = json.loads(before)
    none[0]["rows"][0]["C"]["recall_mismatched"] = None
    assert B.own_minus_next(none)[0]["rows"][0]["C"]["recall"] is None


def test_pins_require_the_g2_next_map_on_every_sentences_output(s2b):
    import clean_prior_s2_read as R
    ent = dict(s_sha256=R.S_SHA256)
    sha, n = B.map_record([1, 0], 2)
    row = dict(C=dict(recall=.5, recall_mismatched=.1), W=dict(recall=.4, recall_mismatched=.0))
    shard = dict(leg_rule="v2-leg-rule-v1", g2_next=B.G2_NEXT, g2_map_sha256=sha, g2_captions=n, gains={}, c_key="k",
                 code_digest="d", rows=[row])
    meta = dict(leg_rule="v2-leg-rule-v1", gains={}, c_key="k", code_digest="d")
    refs = {a: dict(code_digest="d", c_key="k") for a in R.ARMS}
    pins = lambda sh: R.pin_checks(ent, sh, refs, {"C": [meta], "W": [meta]}, smoke=True)    # noqa: E731
    ok = pins([shard, shard])
    assert ok["g2_next"] and ok["g2_one_map"] and ok["g2_next_complete"] and "g2_map_recomputed" not in ok
    assert pins([shard, dict(shard, g2_next=None)])["g2_next"] is False
    assert pins([shard, dict(shard, g2_map_sha256="0" * 64)])["g2_one_map"] is False
    lost = dict(shard, rows=[dict(C=dict(recall=.5, recall_mismatched=None), W=row["W"])])
    assert pins([shard, lost])["g2_next_complete"] is False
    B._expected_map[:] = [(sha, n)]
    try:
        assert pins([shard])["g2_map_recomputed"] is True
        B._expected_map[:] = [B.map_record([0, 1], 2)]
        assert pins([shard])["g2_map_recomputed"] is False
    finally:
        B._expected_map.clear()


def test_the_verdict_reports_own_recall_g2_beside_the_declared_metric(s2b):
    import clean_prior_s2_read as R
    rng = np.random.default_rng(1)
    rows = [dict(i=i, video=f"v{i}", empty=False, text="a", **{a: dict(own=-3., blank_own=-3.2, deranged=-3.4, recall=float(rng.uniform()),
            recall_mismatched=.1, hypothesis="a", frames=10, wrist={"raw": {"pooled": 1.2, "left": 1.2, "right": 1.2},
            "3hz": {"pooled": 1., "left": 1., "right": 1.}}) for a in ("C", "W")}) for i in range(8)]
    shards = [_shard(json.loads(json.dumps(rows))) for _ in range(3)]
    got = R.sentence_conditions(shards)
    assert got["G2_own_recall_report_only"] == B._saved["sentence_conditions"](shards)["G2"]


def test_prefix_equals_form_is_refused(s2b, fake_loader):
    with pytest.raises(SystemExit):
        B.main(["verdict", "--prefix=x"])


def test_s2b_checks_pin_stage_2s_words():
    p = CB.pinned()
    s2 = json.loads((ROOT / "reports/clean_retrain_s2_c1c2_words.json").read_text())
    assert [w["label"] for w in p["words"]] == [w["label"] for w in s2["words"]] and len(p["words"]) == 60
    assert p["c1"]["threshold"] >= .2 and p["c2"]["threshold"] >= .2
    for c, l11c in (("c1", "10000"), ("c2", "20000")):
        hits = sum(w[f"l11c_free_run_hit_{l11c}_leg_rule"] for w in p["words"])
        assert p["l11c_free_run_hits_leg_rule"][l11c] == hits
        exact = max(.2, .8 * hits / 60)
        assert abs(p[c]["exact"] - exact) < 1e-6 and p[c]["threshold"] == round(exact, 4)
        need = p[c]["words_needed"]                          # the threshold admits exactly the reads k/60 >= exact
        assert round(need / 60, 4) >= p[c]["threshold"] > round((need - 1) / 60, 4) and need / 60 >= exact > (need - 1) / 60
    assert (p["c1"]["threshold"], p["c2"]["threshold"]) == (.7333, .7067)


# ---- PT-L1 item 5: stage 2's read and pod scripts and RC0 untouched ---------------------------------------------------

def test_stage_2_files_are_unchanged_from_main():
    files = ["scripts/clean_prior_s2_read.py", "scripts/clean_prior_s2_exposure.py", "scripts/clean_prior_s2_checks.py",
             "scripts/exposure_diagnostic.py", "scripts/timed_vocab_read.py", "scripts/validate_sign_recognizer.py",
             "runpod/fleet/clean_prior_s2.sh", "runpod/fleet/clean_prior_s2_chain.sh", "runpod/fleet/clean_prior_s2_read.sh",
             "runpod/fleet/clean_prior_s2_smoke.sh", "reports/clean_retrain_stage2_rule.md"]
    try:
        r = subprocess.run(["git", "diff", "--quiet", MAIN_S2, "--", *files], cwd=ROOT, capture_output=True)
    except FileNotFoundError:
        pytest.skip("git not available")
    if r.returncode not in (0, 1):
        pytest.skip(f"{MAIN_S2} not in this checkout")
    assert r.returncode == 0


def test_s2b_pod_scripts_differ_from_stage_2_only_where_intended():
    chain = (ROOT / "runpod/fleet/clean_prior_s2b_chain.sh").read_text()
    assert "clean_prior_s2b_exposure.py" in chain and "clean_prior_s2b_checks.py" in chain
    assert "clean_prior_s2_exposure.py" not in chain and "clean_prior_s2_checks.py" not in chain
    assert "clean_prior_s2b.sh" in chain and "clean_prior_s2.sh" not in chain and "S2B_DECLARED" in chain
    env = dict(os.environ, DRY_RUN="1")
    for leg, extra in (("l11c", {}), ("f12", {"INIT_SHA": "x"})):
        s2 = subprocess.run(["bash", "runpod/fleet/clean_prior_s2.sh"], cwd=ROOT, env=dict(env, LEG=leg, **extra),
                            capture_output=True, text=True, check=True).stdout.split("\n")
        s2b = subprocess.run(["bash", "runpod/fleet/clean_prior_s2b.sh"], cwd=ROOT, env=dict(env, LEG=leg, **extra),
                             capture_output=True, text=True, check=True).stdout.split("\n")
        diff = [(a, b) for a, b in zip(s2, s2b) if a != b]
        assert len(s2) == len(s2b)
        expected = [(f"tokens-rvq-clean-s2-p0-{leg}", f"tokens-rvq-clean-s2b-p0-{leg}"), ("0", "1")]
        if leg == "f12":
            expected.insert(1, ("training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00020000.pt",
                                "training-runs/tokens-rvq-clean-s2b-p0-l11c/checkpoints/step-00020000.pt"))
        assert diff == expected, diff
    read = subprocess.run(["bash", "runpod/fleet/clean_prior_s2b_read.sh"], cwd=ROOT,
                          env=dict(env, S2_PHASE="sentences", S2_DRAW="341", C_KEY="k", C_SHA256="s"),
                          capture_output=True, text=True, check=True).stdout
    assert "scripts/clean_prior_s2b_read.py" in read and "round20/clean-prior-s2b" in read


# ---- PT-L4: the avatar never sees the rule ------------------------------------------------------------------------------

def _rc0_rig():
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    intake = ROOT / "Sign Translator Stage Documentation" / "evidence/w1-w2-2026-09-26/source-intake" / "makehuman"
    if not intake.exists():
        pytest.skip("the pinned MakeHuman intake is not in this checkout")
    return load_makehuman_rig(intake)


@pytest.mark.parametrize("seed", [0, 1])
def test_rc0_retarget_is_identical_with_the_legs_invalid(seed):
    from signtranslator.avatar_render.retarget import build_retarget_binding, retarget_state
    rig = _rc0_rig()
    binding = build_retarget_binding(rig)
    st = generated_state(seed, frames=24)
    a = retarget_state(rig, binding, st, allow_inferred=True)
    b = retarget_state(rig, binding, L.apply_to_state(st), allow_inferred=True)
    assert a.local_rotations.tobytes() == b.local_rotations.tobytes()
    assert a.target_globals.tobytes() == b.target_globals.tobytes()


def test_v3_retarget_is_identical_with_the_legs_invalid():
    try:
        from signtranslator.avatar_v3.rig import build_rig
        from signtranslator.avatar_v3.retarget import build_binding, retarget_state
        rig = build_rig(finger_pivots="package")
    except (FileNotFoundError, ImportError, OSError) as error:
        pytest.skip(f"avatar v3 package not available: {error}")
    binding = build_binding(rig)
    st = generated_state(0, frames=24)
    a = retarget_state(rig, binding, st, allow_inferred=True)
    b = retarget_state(rig, binding, L.apply_to_state(st), allow_inferred=True)
    assert a.local_rotations.tobytes() == b.local_rotations.tobytes()
    assert a.target_globals.tobytes() == b.target_globals.tobytes()
    assert a.shape_weights.tobytes() == b.shape_weights.tobytes()
