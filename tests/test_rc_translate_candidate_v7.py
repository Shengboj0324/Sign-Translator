"""RC0 candidate v7 (scripts/rc_translate.py's avatar overlay, configs/rc0/candidate_v7.json): candidate v6 exactly, rendered by
scripts/render_avatar_roll.py. rc0 stays candidate v6; RC0's avatar digest and pins are unchanged; the overlay's pins are the code's;
the overlay runs only with --allow-candidate until its verdict is pinned; the render goes through the roll entry with v7's settings."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import scripts.rc_translate as rc

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
V6 = ROOT / "configs" / "rc0" / "candidate_v6.json"
V7 = ROOT / "configs" / "rc0" / "candidate_v7.json"


def overlay():
    return json.loads(V7.read_text())


def test_rc0_names_v7_once_its_read_adopted_it(monkeypatch):
    """The switch: the declared read's rule and stored verdict are pinned; rc0's configuration alias stays candidate v6 (v7's base),
    and ``rc0_spec`` makes rc0 run candidate v7's overlay; without the pins rc0 is candidate v6 as before."""
    assert rc.CONFIG_ALIASES[rc.RC0_ALIAS] == rc.CANDIDATE_V6 == rc.RC0_TARGET
    assert rc.CANDIDATE_V7_NAME not in rc.CONFIG_ALIASES and rc.AVATAR_OVERLAYS == {rc.CANDIDATE_V7_NAME: V7}
    rule = ROOT / "reports" / "rc0_forearm_v7_rule.md"
    assert rc.V7_RULE_SHA256 == hashlib.sha256(rule.read_bytes()).hexdigest() and rc.v7_adopted()
    local = json.loads((ROOT / "reports" / "rc0_forearm_v7_verdict.json").read_text())
    assert local["verdict"] == "ADOPT" and local["adopt"] is True and local["void"] is False and local["rule_sha256"] == rc.V7_RULE_SHA256
    assert hashlib.sha256(json.dumps(local, indent=1, sort_keys=True, default=float).encode()).hexdigest() == rc.V7_VERDICT_SHA256
    assert rc.parse_args(["Hi.", "--out", "v.mp4"]).config == "rc0" and rc.rc0_spec("rc0") == rc.CANDIDATE_V7_NAME
    monkeypatch.setattr(rc, "V7_VERDICT_SHA256", None)
    assert rc.rc0_spec("rc0") == "rc0"


def test_rc0_avatar_digest_and_pins_are_unchanged():
    assert rc.avatar_code_digest() == rc.RC0_AVATAR_CODE_DIGEST == json.loads(V6.read_text())["avatar"]["code_digest"]
    assert rc.canonical_sha256(json.loads(V6.read_text())) == rc.CANDIDATE_V6_CONFIG_SHA256
    for name, n in (("candidate_v4_code_pins.json", 177), ("candidate_v5_code_pins.json", 185), ("candidate_v6_code_pins.json", 8)):
        d = json.loads((ROOT / "configs" / "rc0" / name).read_text())
        files = d.get("files", d)
        assert len(files) == n, name
    assert hashlib.sha256((ROOT / "configs/rc0/candidate_v6_code_pins.json").read_bytes()).hexdigest() == rc.WF_CODE_PINS_SHA256
    assert not set(rc.AVATAR_V7_EXTRA) & set(rc.AVATAR_IMPORTS)            # the roll renderer sits outside RC0's closure


def test_the_overlay_pins_are_the_code_here():
    o, _ = rc.load_overlay(V7)
    a = o["avatar"]
    assert a["code_digest"] == rc.avatar_v7_code_digest() != rc.avatar_code_digest()
    assert o["base_config_sha256"] == rc.canonical_sha256(json.loads(V6.read_text()))
    assert a["blender_version"] == json.loads(V6.read_text())["avatar"]["blender_version"]
    assert a["resolution"] == json.loads(V6.read_text())["avatar"]["resolution"]
    if BLENDER.exists():
        assert a["render_settings_sha256"] == rc.render_settings_core_sha256(a["resolution"], BLENDER, options=rc.v7_render_options())
        assert a["render_settings_sha256"] != json.loads(V6.read_text())["avatar"]["render_settings_sha256"]


def test_the_v7_closure_is_rc0s_plus_the_roll_files_and_its_imports_stay_inside():
    files = {str(f.relative_to(ROOT)) for f in rc.avatar_v7_code_files(ROOT)}
    assert files == {str(f.relative_to(ROOT)) for f in rc.avatar_code_files(ROOT)} | set(rc.AVATAR_V7_EXTRA)
    closure = set(rc.AVATAR_IMPORTS)
    for f in rc.AVATAR_V7_EXTRA:
        for g in rc._imports_of(ROOT, ROOT / f):
            rel = str(Path(g).resolve().relative_to(ROOT))
            assert rel in closure or rel in rc.AVATAR_V7_EXTRA, (f, rel)


def test_a_roll_file_change_moves_v7s_digest_only(tmp_path):
    import shutil
    for f in rc.avatar_v7_code_files(ROOT):
        t = tmp_path / f.relative_to(ROOT)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, t)
    v6, v7 = rc.avatar_code_digest(tmp_path), rc.avatar_v7_code_digest(tmp_path)
    assert (v6, v7) == (rc.avatar_code_digest(), rc.avatar_v7_code_digest())
    with open(tmp_path / "signtranslator/avatar_roll/forearm_roll.py", "a") as f:
        f.write("\n# change\n")
    assert rc.avatar_code_digest(tmp_path) == v6 and rc.avatar_v7_code_digest(tmp_path) != v7


@pytest.mark.parametrize("edit, message", [
    (lambda o: o.update(base_config_sha256="0" * 64), "base"),
    (lambda o: o.update(base="rc0-candidate-v5"), "base"),
    (lambda o: o["avatar"].update(entry="scripts/render_avatar.py"), "entry"),
    (lambda o: o["avatar"].update(code_digest=rc.RC0_AVATAR_CODE_DIGEST), "RC0's own digest"),
    (lambda o: o["avatar"]["fix"].update(share=.6), "fix"),
    (lambda o: o["avatar"].update(resolution=767), "resolution"),
    (lambda o: o.update(status="official"), "status"),
    (lambda o: o.pop("description"), "exactly the fields"),
    (lambda o: o["avatar"].update(extra=1), "avatar: exactly"),
])
def test_an_edited_overlay_is_refused(tmp_path, edit, message):
    o = overlay()
    edit(o)
    path = tmp_path / "v7.json"
    path.write_text(json.dumps(o))
    assert rc.is_avatar_overlay(str(path))
    with pytest.raises(SystemExit, match=message):
        rc.load_overlay(path)


def test_overlay_detection():
    assert rc.is_avatar_overlay("rc0-candidate-v7") and rc.is_avatar_overlay(str(V7))
    assert not rc.is_avatar_overlay("rc0") and not rc.is_avatar_overlay(str(V6)) and not rc.is_avatar_overlay("nope.json")


def test_v7_is_refused_without_allow_candidate_before_anything_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr(rc, "V7_VERDICT_SHA256", None)                  # before adoption
    monkeypatch.setattr(rc, "load_switched", lambda *a, **k: pytest.fail("the base must not load"))
    out = tmp_path / "v.mp4"
    with pytest.raises(SystemExit, match="--allow-candidate"):
        rc.main(["translate", "Hello.", "--config", "rc0-candidate-v7", "--out", str(out), "--work-dir", str(tmp_path)])
    assert not any(tmp_path.iterdir())


def test_v7_loads_its_base_switched_only_and_refuses_a_fallback(tmp_path, monkeypatch):
    seen = {}
    v5 = json.loads((ROOT / "configs/rc0/candidate_v5.json").read_text())

    def fake(spec, **kw):
        seen.update(spec=spec, **kw)
        return v5, "f" * 64, dict(on=False, reason="x"), dict(to="rc0-candidate-v5")
    monkeypatch.setattr(rc, "load_switched", fake)
    monkeypatch.setattr(rc, "open_store", lambda *a: None)
    monkeypatch.setattr(rc, "v7_switch", lambda store, spec="r2": dict(on=True, reason="test"))
    with pytest.raises(SystemExit, match="did not run as rc0-candidate-v6"):
        rc.main(["translate", "Hello.", "--config", "rc0-candidate-v7", "--allow-candidate", "--no-render", "--state-out",
                 str(tmp_path / "s.npz"), "--work-dir", str(tmp_path)])
    assert seen["spec"] == "rc0-candidate-v6" and seen["require_switch"] is True and seen["allow_candidate"] is False


def test_v7_from_state_record_names_the_overlay_and_keeps_the_state(tmp_path, monkeypatch):
    from tests.test_generation_signing_space import signer_state
    v6 = json.loads(V6.read_text())
    monkeypatch.setattr(rc, "rerender_config", lambda spec: (v6, "a" * 64, None) if spec == "rc0-candidate-v6" else pytest.fail(spec))
    src = tmp_path / "given.npz"
    sha = signer_state(2, frames=6).save(src)
    assert rc.main(["translate", "--from-state", str(src), "--sha256", sha, "--config", "rc0-candidate-v7", "--allow-candidate",
                    "--no-render", "--state-out", str(tmp_path / "o.npz"), "--work-dir", str(tmp_path / "w")]) == 0
    rec = json.loads((tmp_path / "o.json").read_text())
    ov = rec["config"]["avatar_overlay"]
    assert ov["name"] == "rc0-candidate-v7" and ov["base"] == "rc0-candidate-v6" and ov["avatar"]["entry"] == rc.V7_ENTRY
    assert ov["adopted"] is True and rec["config"]["requested"] == "rc0-candidate-v7"
    assert rec["config"]["sha256"] == rc.CANDIDATE_V6_CONFIG_SHA256              # the state's configuration is v6's
    v7w = [w for w in rec["warnings"] if w.startswith("rc0-candidate-v7:")]
    assert rec["form"].startswith("rc0-candidate-v7") and len(v7w) == 1 and "not adopted" not in v7w[0]
    assert hashlib.sha256((tmp_path / "o.npz").read_bytes()).hexdigest() == rec["state"]["sha256"]


@pytest.mark.skipif(not BLENDER.exists(), reason="local Blender is not installed")
def test_check_avatar_with_the_overlay_uses_the_roll_renderer():
    v6 = json.loads(V6.read_text())
    o = overlay()
    got = rc.check_avatar(v6, BLENDER, overlay=o)
    assert got["avatar_code_digest"] == o["avatar"]["code_digest"] and got["entry"] == rc.V7_ENTRY
    assert got["rc0_avatar_code_digest"] == rc.RC0_AVATAR_CODE_DIGEST
    assert got["render_settings_sha256"] != rc.check_avatar(v6, BLENDER)["render_settings_sha256"]
    for field, value, message in (("code_digest", "0" * 64, "renderer's code"), ("render_settings_sha256", "0" * 64, "render settings")):
        bad = copy.deepcopy(o)
        bad["avatar"][field] = value
        with pytest.raises(SystemExit, match=message):
            rc.check_avatar(v6, BLENDER, overlay=bad)


def test_render_runs_the_named_entry(tmp_path, monkeypatch):
    import subprocess
    calls = []

    class Done:
        returncode = 0
        stderr = ""
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append(cmd) or Done())
    (tmp_path / "verification.json").write_text("{}")
    rc.render(tmp_path / "s.npz", "a" * 64, tmp_path, resolution=768, blender=BLENDER, nice=0, entry=rc.V7_ENTRY)
    rc.render(tmp_path / "s.npz", "a" * 64, tmp_path, resolution=768, blender=BLENDER, nice=0)
    assert calls[0][1].endswith("scripts/render_avatar_roll.py") and calls[1][1].endswith("scripts/render_avatar.py")
    with pytest.raises(SystemExit, match="unknown renderer"):
        rc.render(tmp_path / "s.npz", "a" * 64, tmp_path, resolution=768, blender=BLENDER, entry="scripts/other.py")


def test_the_roll_wrappers_options_are_rc_translates():
    import render_avatar as ra
    import render_avatar_roll as rr
    assert rc.v7_render_options() == rr.options_with_roll(ra.render_options_for())
    assert rc.v7_render_options("b" * 64)["face_baseline_file_sha256"] == "b" * 64
    assert rc.v7_render_options()["forearm_roll"] == overlay()["avatar"]["fix"]


# ---- after adoption: rc0 names candidate v7 while its stored verdict switches it on ------------------------------------------

class DictStore:
    def __init__(self, objects):
        self.objects = objects

    def exists(self, key):
        return key in self.objects

    def get(self, key):
        return self.objects[key]


def verdict(**over):
    v = dict(kind=rc.V7_VERDICT_KIND, rule_sha256="r" * 64, void=False, verdict="ADOPT", adopt=True)
    v.update(over)
    return json.dumps(v).encode()


def pin(monkeypatch, raw):
    monkeypatch.setattr(rc, "V7_RULE_SHA256", "r" * 64)
    monkeypatch.setattr(rc, "V7_VERDICT_SHA256", hashlib.sha256(raw).hexdigest())


def test_v7_switch_reads_the_pinned_verdict(monkeypatch):
    raw = verdict()
    monkeypatch.setattr(rc, "V7_VERDICT_SHA256", None)
    assert not rc.v7_switch(DictStore({rc.V7_VERDICT_KEY: raw}))["on"]            # nothing pinned
    pin(monkeypatch, raw)
    assert rc.v7_switch(DictStore({rc.V7_VERDICT_KEY: raw}))["on"]
    assert not rc.v7_switch(DictStore({}))["on"]
    assert not rc.v7_switch(DictStore({rc.V7_VERDICT_KEY: raw}), "dir:/x")["on"]
    for bad in (verdict(void=True), verdict(verdict="NOT ADOPTED", adopt=False), verdict(kind="x"), verdict(rule_sha256="q" * 64)):
        pin(monkeypatch, bad)
        assert not rc.v7_switch(DictStore({rc.V7_VERDICT_KEY: bad}))["on"]
    pin(monkeypatch, raw)
    assert "not the one pinned" in rc.v7_switch(DictStore({rc.V7_VERDICT_KEY: verdict(extra=1)}))["reason"]


def test_rc0_names_v7_only_once_adopted(monkeypatch):
    monkeypatch.setattr(rc, "V7_VERDICT_SHA256", None)
    assert rc.rc0_spec("rc0") == "rc0" and rc.rc0_spec("rc0-candidate-v6") == "rc0-candidate-v6"
    pin(monkeypatch, verdict())
    assert rc.rc0_spec("rc0") == rc.CANDIDATE_V7_NAME and rc.rc0_spec("rc0-candidate-v6") == "rc0-candidate-v6"


@pytest.mark.parametrize("on", [True, False])
def test_adopted_rc0_runs_v7_or_falls_back_to_v6(tmp_path, monkeypatch, capsys, on):
    pin(monkeypatch, verdict())
    v6 = json.loads(V6.read_text())
    seen = {}
    monkeypatch.setattr(rc, "open_store", lambda *a: None)
    monkeypatch.setattr(rc, "v7_switch", lambda store, spec="r2": dict(on=on, reason="test"))

    def fake(spec, **kw):
        seen.update(spec=spec, **kw)
        raise SystemExit("stop after loading")
    monkeypatch.setattr(rc, "load_switched", fake)
    with pytest.raises(SystemExit, match="stop after loading"):
        rc.main(["translate", "Hello.", "--no-render", "--state-out", str(tmp_path / "s.npz"), "--work-dir", str(tmp_path)])
    assert seen["spec"] == "rc0-candidate-v6" and seen["require_switch"] is on and seen["allow_candidate"] is False
    assert ("falling back" in capsys.readouterr().err) is (not on)
    del v6


def test_rc0_names_v7_only_while_rc0_is_candidate_v6(monkeypatch, tmp_path):
    assert rc.rc0_spec("rc0") == rc.CANDIDATE_V7_NAME
    monkeypatch.setattr(rc, "CONFIG_ALIASES", dict(rc.CONFIG_ALIASES, rc0=tmp_path / "other.json"))
    assert rc.rc0_spec("rc0") == "rc0"
