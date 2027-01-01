"""The RC0 forearm-roll v7 no-harm read (scripts/rc0_forearm_v7_read.py): the decision (N1, N2, V2), the A/A and pair checks, the
render lock, the allocation and window rules, the declared-rule guard, and the motion invariants on a real clip-like state."""
import hashlib
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

import scripts.rc0_forearm_v7_read as R

ROOT = Path(__file__).resolve().parents[1]


def crops(per_person: dict, letters="abcde") -> list:
    """per_person: person -> list of (today correct, roll correct) per crop; letters cycle."""
    rows = []
    for p, pairs in per_person.items():
        for k, (t, r) in enumerate(pairs):
            ch = letters[k % len(letters)]
            rows.append(dict(person=p, letter=ch, clip=f"{p}-c{k // 5}", read=dict(today=ch if t else "x", today_roll=ch if r else "x")))
    return rows


def fulls(per_person: dict) -> list:
    return [dict(person=p, clip=f"{p}-c{k}", today_cer=a, today_roll_cer=b) for p, v in per_person.items() for k, (a, b) in enumerate(v)]


def same_everywhere(n=15, k=40, acc=.8):
    rng = np.random.default_rng(0)
    pp = {f"p{i}": [(c, c) for c in rng.random(k) < acc] for i in range(n)}
    ff = {f"p{i}": [(.05, .05)] * 10 for i in range(n)}
    return crops(pp), fulls(ff)


# ---- decision ---------------------------------------------------------------------------------------------------------

def test_identical_arms_adopt():
    rows, full = same_everywhere()
    d = R.decide(rows, full)
    assert d["adopt"] and d["N1"]["mean"] == 0 and d["N1"]["passed"] and d["N2"]["passed"] and d["V2"]["passed"]
    assert d["persons"] == 15 and d["N1"]["margin"] == -0.02


def test_a_confident_drop_fails_n1():
    rng = np.random.default_rng(1)
    pp = {}
    for i in range(15):
        t = rng.random(40) < .8
        r = t & (rng.random(40) > .15)                     # the roll arm loses about 12 points everywhere
        pp[f"p{i}"] = list(zip(t, r))
    d = R.decide(crops(pp), fulls({f"p{i}": [(.05, .05)] * 5 for i in range(15)}))
    assert not d["N1"]["passed"] and not d["adopt"]


def test_n1_is_a_bound_not_a_mean():
    """A small mean loss (about -0.017) with a spread fails when its lower bound passes -0.02."""
    pp = {}
    for i in range(15):
        loss = 2 if i % 3 == 0 else 0
        pp[f"p{i}"] = [(True, k >= loss) for k in range(40)]
    d = R.decide(crops(pp), fulls({f"p{i}": [(.05, .05)] for i in range(15)}))
    assert -0.02 < d["N1"]["mean"] < 0 and d["N1"]["lower"] < -0.02 and not d["N1"]["passed"]


def test_one_letter_confidently_harmed_fails_n2_only():
    pp = {}
    for i in range(15):
        pairs = []
        for k in range(60):
            ch_is_a = k % 5 == 0
            pairs.append((True, not ch_is_a))              # every "a" crop lost by the roll arm, the rest identical
        pp[f"p{i}"] = pairs
    rows = crops(pp)
    d = R.decide(rows, fulls({f"p{i}": [(.05, .05)] for i in range(15)}))
    assert "A" in d["N2"]["harm"] and not d["N2"]["passed"] and not d["adopt"]


def test_a_letter_under_20_crops_is_not_tested():
    rows, full = same_everywhere(n=3, k=5)
    d = R.decide(rows, full)
    assert d["N2"]["letters"] == {} and d["N2"]["family"] == 0


def test_v2_fails_on_confident_cer_harm_and_is_invalid_without_readings():
    rows, _ = same_everywhere()
    worse = fulls({f"p{i}": [(.05, .12), (.05, .10)] for i in range(15)})
    d = R.decide(rows, worse)
    assert d["V2"]["lower"] > 0.02 and not d["V2"]["passed"] and not d["adopt"]
    missing = fulls({f"p{i}": [(.05, None)] for i in range(15)})
    d = R.decide(rows, missing)
    assert d["V2"]["passed"] is None and not d["adopt"]
    assert R.decide(rows, [])["V2"]["passed"] is None


def test_v2_noise_without_harm_passes():
    rows, _ = same_everywhere()
    rng = np.random.default_rng(3)
    noisy = fulls({f"p{i}": [(.05, .05 + d) for d in rng.normal(0, .02, 10)] for i in range(15)})
    assert R.decide(rows, noisy)["V2"]["passed"]


# ---- checks -------------------------------------------------------------------------------------------------------------

def rec(png, bundle_file="b", frames=None, arrays=None):
    return dict(png=list(png), bundle=dict(file=bundle_file, frames=frames or {}, arrays=arrays or {}), video_sha256="v", hol_sha256="h")


def test_aa_needs_every_frame_and_the_bundle_identical():
    a = rec(["1", "2", "3"])
    assert R.aa_check(a, rec(["1", "2", "3"]))["ok"]
    other_video = rec(["1", "2", "3"])
    other_video["video_sha256"] = "w"
    assert not R.aa_check(a, other_video)["ok"]                         # the encoder must reproduce too
    other_hol = rec(["1", "2", "3"])
    other_hol["hol_sha256"] = "g"
    assert not R.aa_check(a, other_hol)["ok"]                           # and the extraction
    bad = R.aa_check(a, rec(["1", "X", "3"]))
    assert not bad["ok"] and bad["png_frames_differing"] == 1
    assert not R.aa_check(a, rec(["1", "2", "3"], bundle_file="c"))["ok"]
    assert not R.aa_check(rec([]), rec([]))["ok"]                       # an empty render proves nothing


def pair_setup(tmp_path, changed, png0, png1, v0, v1, arrays1=None, o1_shift=0., roll=True):
    inv = dict(changed_frames=changed, frames=len(png0))
    d0, d1 = tmp_path / "a", tmp_path / "b"
    for d, shift in ((d0, 0.), (d1, o1_shift)):
        d.mkdir()
        o = np.zeros((len(png0), 21, 3), dtype=np.float32)
        o[..., 0] += shift
        np.savez(d / "oracle.npz", left=o, right=o)
    r0 = rec(png0, frames={"body.vertices": v0}, arrays={"body.faces": "f", "provenance": "p0", "camera.selfie": "c"})
    r1 = rec(png1, frames={"body.vertices": v1}, arrays=arrays1 or {"body.faces": "f", "provenance": "p1", "camera.selfie": "c"})
    r1["forearm_roll"] = dict(version="forearm-roll-v1") if roll else None
    return inv, r0, r1, d0, d1


def test_pair_checks_pass_when_only_changed_frames_differ(tmp_path):
    inv, r0, r1, d0, d1 = pair_setup(tmp_path, [1], ["a", "b", "c"], ["a", "B", "c"], ["x", "y", "z"], ["x", "Y", "z"])
    out = R.pair_checks(inv, r0, r1, d0, d1, 720, 1280)
    assert out["ok"] and out["png_changed_frames_differing"] == 1 and out["unchanged_frames"] == 2


@pytest.mark.parametrize("case", ["png", "vertex", "array", "oracle", "roll"])
def test_pair_checks_fail_on_any_unchanged_difference(tmp_path, case):
    png1 = ["a", "b", "C"] if case == "png" else ["a", "B", "c"]
    v1 = ["x", "y", "Z"] if case == "vertex" else ["x", "Y", "z"]
    arrays1 = {"body.faces": "g", "provenance": "p1", "camera.selfie": "c"} if case == "array" else None
    inv, r0, r1, d0, d1 = pair_setup(tmp_path, [1], ["a", "b", "c"], png1, ["x", "y", "z"], v1, arrays1=arrays1,
                                     o1_shift=1e-5 if case == "oracle" else 0., roll=case != "roll")
    assert not R.pair_checks(inv, r0, r1, d0, d1, 720, 1280)["ok"]


def test_aa_pick_is_salted_and_fixed():
    names = [f"clip{i}.mp4" for i in range(50)]
    a = R.aa_pick(names)
    assert len(a) == 5 and a == R.aa_pick(list(reversed(names)))
    assert a == sorted(names, key=lambda v: hashlib.sha256((R.AA_SALT + v).encode()).hexdigest())[:5]


# ---- the lock ----------------------------------------------------------------------------------------------------------

def test_the_lock_is_exclusive_and_released(tmp_path):
    lock = tmp_path / "blender.lock.d"
    order = []

    def hold(tag, secs):
        with R.blender_lock(lock, poll=.01):
            order.append(f"{tag}+")
            time.sleep(secs)
            order.append(f"{tag}-")
    t = threading.Thread(target=hold, args=("A", .3))
    t.start()
    time.sleep(.05)
    hold("B", 0)
    t.join()
    assert order == ["A+", "A-", "B+", "B-"] and not lock.exists()


def test_the_lock_is_released_on_error_and_waits_for_a_foreign_holder(tmp_path):
    lock = tmp_path / "blender.lock.d"
    with pytest.raises(RuntimeError):
        with R.blender_lock(lock, poll=.01):
            raise RuntimeError("render failed")
    assert not lock.exists()
    lock.mkdir()                                                   # another agent holds it
    threading.Timer(.2, lock.rmdir).start()
    t = time.time()
    note = {}
    with R.blender_lock(lock, poll=.01, note=note):
        assert time.time() - t >= .15 and note["lock_wait_s"] >= .1
    assert not lock.exists()


def test_the_lock_path_is_the_shared_one():
    assert R.LOCK_DIR == Path.home() / ".sign-translator-ops" / "blender.lock.d"


# ---- population -----------------------------------------------------------------------------------------------------------

def test_the_allocation_is_the_salted_half_of_the_committed_list():
    a = json.loads(R.ALLOCATION_FILE.read_text())
    listing = json.loads(R.LIST_FILE.read_text())
    persons = {(r["split"], r["signer"]) for r in listing["rows"]}
    ranked = sorted(persons, key=lambda p: hashlib.sha256((a["salt"] + p[1]).encode()).hexdigest())
    assert [(x["split"], x["signer"]) for x in a["forearm_v7"]] == ranked[:15]
    assert [(x["split"], x["signer"]) for x in a["reserved_avatar_v3"]] == ranked[15:]
    assert a["list_sha256"] == R.LIST_SHA256 == hashlib.sha256(R.LIST_FILE.read_bytes()).hexdigest()
    assert len(persons) == 30


def test_the_window_is_the_annotated_span_plus_the_pad():
    row = dict(span_s=[101., 104.], clip_s=[100., 105.])
    t = np.arange(0, 5, .1)
    keep, span = R.window(row, t)
    assert np.isclose(t[keep[0]], .7) and np.isclose(t[keep[-1]], 4.3)
    assert np.isclose(t[span[0]], 1.) and np.isclose(t[span[-1]], 4.)


def test_the_declared_guard_refuses_a_draft_or_another_rule(tmp_path):
    rule = tmp_path / "r.md"
    rule.write_text("# rule (draft)\nDeclared 2027-01-01 22:00 UTC\n")
    with pytest.raises(SystemExit, match="not declared"):
        R.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)
    rule.write_text("# rule\nno line\n")
    with pytest.raises(SystemExit, match="not declared"):
        R.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)
    rule.write_text("# rule\nDeclared 2027-01-01 22:00 UTC\nCode digest: `" + "0" * 64 + "`\n")
    with pytest.raises(SystemExit, match="SHA-256 differs"):
        R.declared_rule("1" * 64, rule)
    if R.DRAW_FILE.exists():
        with pytest.raises(SystemExit, match="code digest"):
            R.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)


def test_the_code_digest_covers_the_fix_and_the_harness(tmp_path):
    import shutil
    files = R.code_files(ROOT)
    assert "signtranslator/pose/rotations.py" in files and "scripts/rc_translate.py" in files      # transitive imports covered
    if not (ROOT / "reports/rc0_forearm_v7_draw.json").exists():
        pytest.skip("the draw is not written yet")
    for f in files:
        t = tmp_path / f
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / f, t)
    base = R.code_digest(tmp_path)
    assert base == R.code_digest()
    for f in ("signtranslator/avatar_roll/forearm_roll.py", "scripts/render_avatar_roll.py", "signtranslator/avatar_render/collision.py"):
        with open(tmp_path / f, "a") as h:
            h.write("\n#\n")
        assert R.code_digest(tmp_path) != base
        base = R.code_digest(tmp_path)


# ---- power simulation ---------------------------------------------------------------------------------------------------

def test_simulate_adopts_the_null_and_rejects_a_real_harm():
    rng = np.random.default_rng(5)
    pp = {f"d{i}": [(c, c) for c in rng.random(30) < .8] for i in range(16)}
    rows, full = crops(pp), fulls({f"d{i}": [(.05, .05)] * 6 for i in range(16)})
    null = R.simulate(rows, full, 15, 12, sims=40, seed=1)
    harm = R.simulate(rows, full, 15, 12, sims=40, seed=1, shift=-0.08)
    assert null["adoption_probability"] == 1.0 and harm["adoption_probability"] < 0.2


# ---- motion invariants (real rig) ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def av():
    return R.avatar()


def test_motion_invariants_hold_for_the_fix_and_catch_a_moved_joint(av):
    from dataclasses import replace
    from signtranslator.generation import fingerspelling as fs
    state = fs.build_state([fs._rest_key("Right")] * 6, [fs._rest_key("Left")] * 6, np.arange(6) / 30., sample_id="t", clock_id="t-c")
    m0, _ = R.arm_motion(av, state, "today")
    m1, c1 = R.arm_motion(av, state, "today_roll")
    inv = R.motion_invariants(av, m0, m1)
    assert inv["ok"] and inv["joint_max_diff"] <= 1e-9 and "forearm_roll" in c1
    bad = np.array(m1.local_rotations, copy=True)
    i = list(av.rig.bone_names).index("upperarm01.R")
    c, s = np.cos(.1), np.sin(.1)
    bad[2, i] = bad[2, i] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    out = R.motion_invariants(av, m0, replace(m1, local_rotations=bad))
    assert not out["ok"] and "upperarm01.R" in out["local_rotation_bones"] and 2 in out["changed_frames"]


# ---- reproducibility -------------------------------------------------------------------------------------------------------

def test_the_single_thread_encoder_is_reproducible_and_changes_only_threads(tmp_path):
    from signtranslator.generation.stream_render import encode_timestamped_video
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    frames = [np.roll(base, k, axis=1) for k in range(40)]
    t = np.arange(40) / 30.
    shas = []
    for k in range(3):
        with R.single_thread_encoder():
            encode_timestamped_video(frames, t, tmp_path / f"v{k}.mp4", quality="constant")
        shas.append(hashlib.sha256((tmp_path / f"v{k}.mp4").read_bytes()).hexdigest())
    assert len(set(shas)) == 1
    import av
    seen = {}
    real = av.open
    with R.single_thread_encoder():
        assert av.open is not real
        with av.open(str(tmp_path / "x.mp4"), mode="w") as c:
            s = c.add_stream("libx264", rate=30)
            s.options = {"preset": "slow"}
            seen.update(s.options)
    assert av.open is real and seen == {"preset": "slow", "threads": "1"}


def test_sigterm_releases_the_lock_and_stops_the_child(tmp_path):
    import subprocess
    import sys
    lock = tmp_path / "blender.lock.d"
    code = (f"import sys, signal, subprocess; sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import scripts.rc0_forearm_v7_read as R\n"
            "signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))\n"
            f"with R.blender_lock(__import__('pathlib').Path({str(lock)!r}), poll=.01):\n"
            "    print('held', flush=True); subprocess.run(['sleep', '30'])\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "held" and lock.exists()
    time.sleep(.3)
    p.terminate()
    assert p.wait(10) == 143 and not lock.exists()
    p.stdout.close()


# ---- the render loop (stubbed renders) --------------------------------------------------------------------------------------

def stub_loop(monkeypatch, tmp_path, fail=(), aa_diff=False, pair_bad=()):
    import fingerspelling_render_transfer as T
    monkeypatch.setattr(R, "avatar", lambda: object())
    monkeypatch.setattr(T, "source_state", lambda rec, *a: (rec, None))
    monkeypatch.setattr(R, "arm_motion", lambda av, state, arm: (dict(arm=arm, clip=state), {"forearm_roll": {"version": "forearm-roll-v1"}}))
    monkeypatch.setattr(R, "motion_invariants", lambda av, a, b: dict(ok=True, changed_frames=[1], frames=3))
    calls = collections_counter = {}

    def render(av, m, cam, d, times, blender, arm, roll_record=None):
        clip = m["clip"]
        n = calls.setdefault((clip, arm), 0)
        calls[(clip, arm)] = n + 1
        if clip in fail:
            return dict(arm=arm, failed=True)
        png = ["a", "b", "c"] if not (aa_diff and n) else ["a", "X", "c"]
        return dict(arm=arm, png=png, bundle=dict(file="f", frames={}, arrays={}), video_sha256="v", hol_sha256="h",
                    forearm_roll=roll_record)
    monkeypatch.setattr(R, "render_quiet", render)
    monkeypatch.setattr(R, "pair_checks", lambda inv, r0, r1, d0, d1, w, h: dict(ok=not any(str(d0).endswith(c) for c in pair_bad)))
    items = [dict(video_name=f"c{i}", person=f"p{i % 3}") for i in range(6)]
    return R.render_and_check(items, lambda it: (it["video_name"], None, None, None, np.arange(3) / 30., "abc"), tmp_path, "blender",
                              ["c0", "c1"]), calls


def test_the_loop_passes_clean_renders(monkeypatch, tmp_path):
    res, calls = stub_loop(monkeypatch, tmp_path)
    ck = res["checks"]
    assert ck["motion_ok"] and ck["pairs_ok"] and ck["aa_ok"] and ck["failed_or_contended"] == []
    assert calls[("c0", "today")] == 2 and calls[("c2", "today")] == 1 and len(res["aa"]) == 4


def test_the_loop_flags_failures_aa_and_pairs(monkeypatch, tmp_path):
    assert stub_loop(monkeypatch, tmp_path / "a", fail=("c3",))[0]["checks"]["failed_or_contended"] == ["c3"]
    assert not stub_loop(monkeypatch, tmp_path / "b", aa_diff=True)[0]["checks"]["aa_ok"]
    assert not stub_loop(monkeypatch, tmp_path / "c", pair_bad=("c4",))[0]["checks"]["pairs_ok"]
    res = stub_loop(monkeypatch, tmp_path / "d", fail=("c0",))[0]
    assert not res["checks"]["aa_ok"]                                   # an A/A clip whose first render failed proves nothing


def test_v2_is_non_inferiority():
    rows, _ = same_everywhere()
    rng = np.random.default_rng(4)
    wide = fulls({f"p{i}": [(.05, .05 + d) for d in rng.normal(.01, .06, 3)] for i in range(15)})
    d = R.decide(rows, wide)
    assert d["V2"]["lower"] < 0.02 < d["V2"]["upper"] and not d["V2"]["passed"] and not d["adopt"]
    one = fulls({"p0": [(.05, .05)]})
    assert R.decide(rows, one)["V2"]["passed"] is None                 # one person: no bound, INVALID


def test_an_unchanged_clip_must_give_the_same_video_and_extraction(tmp_path):
    inv, r0, r1, d0, d1 = pair_setup(tmp_path, [], ["a", "b", "c"], ["a", "b", "c"], ["x", "y", "z"], ["x", "y", "z"])
    assert R.pair_checks(inv, r0, r1, d0, d1, 720, 1280)["ok"]
    r1["video_sha256"] = "other"
    out = R.pair_checks(inv, r0, r1, d0, d1, 720, 1280)
    assert not out["ok"] and not out["unchanged_clip_video_and_extraction_identical"]


def test_a_stop_is_never_caught_as_a_failed_render(monkeypatch, tmp_path):
    def stop(*a, **k):
        raise R.Stop("SIGTERM")
    monkeypatch.setattr(R, "render_one", stop)
    with pytest.raises(R.Stop):
        R.render_quiet(None, None, None, tmp_path / "r", [0.], "blender", "today")
    calls = []

    def fail(*a, **k):
        calls.append(1)
        raise SystemExit("Blender failed")
    monkeypatch.setattr(R, "render_one", fail)
    assert R.render_quiet(None, None, None, tmp_path / "r", [0.], "blender", "today")["failed"] and len(calls) == 2


def test_contention_waits_for_quiet_before_rerendering(monkeypatch, tmp_path):
    seen, waits = [], []

    def render(av, m, cam, out_dir, *a, **k):
        seen.append(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        return dict(other_blender_pids=[1] if len(seen) < 3 else [], blender_seconds=1.)
    monkeypatch.setattr(R, "render_one", render)
    monkeypatch.setattr(R, "wait_quiet", lambda *a, **k: waits.append(1) or 0.)
    out = R.render_quiet(None, None, None, tmp_path / "r", [0.], "blender", "today")
    assert len(seen) == 3 and len(waits) == 2 and not out.get("contended")
    seen.clear()
    monkeypatch.setattr(R, "render_one", lambda av, m, cam, out_dir, *a, **k: seen.append(1) or out_dir.mkdir(parents=True, exist_ok=True)
                        or dict(other_blender_pids=[9], blender_seconds=1.))
    assert R.render_quiet(None, None, None, tmp_path / "s", [0.], "blender", "today")["contended"] and len(seen) == R.MAX_CONTENDED + 1


def test_wait_quiet_returns_after_a_quiet_spell(monkeypatch):
    state = iter([[1], [1], [], [], [], [], [], [], [], []])
    monkeypatch.setattr(R, "blender_processes", lambda *a: next(state, []))
    assert R.wait_quiet(quiet_s=.05, cap_s=5, poll=.02) < 2


def test_the_encoder_context_opens_with_one_thread(tmp_path):
    import av
    with R.single_thread_encoder():
        with av.open(str(tmp_path / "x.mp4"), mode="w") as c:
            s = c.add_stream("libx264", rate=30)
            s.width, s.height, s.pix_fmt = 64, 64, "yuv420p"
            s.options = {"preset": "slow"}
            for k in range(3):
                for pkt in s.encode(av.VideoFrame.from_ndarray(np.full((64, 64, 3), k * 40, np.uint8), format="rgb24")):
                    c.mux(pkt)
            assert s.codec_context.thread_count == 1
            for pkt in s.encode():
                c.mux(pkt)


def test_touched_crops_are_reported_not_decided():
    rows, full = same_everywhere()
    for r in rows[:100]:
        r["touched"] = True
    d = R.decide(rows, full)
    assert d["N1_touched_report_only"]["crops"] == 100 and d["adopt"]
