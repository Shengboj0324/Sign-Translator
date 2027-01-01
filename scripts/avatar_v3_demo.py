"""Side-by-side demo: RC0's avatar next to avatar v3, on the ten public RC0 demo sentences (docs/RC0_DEMO.md, v1-01..10).

    avatar_v3_demo.py run --work-dir DIR [--ids v1-01,...] [--quality bulk|demo]
    avatar_v3_demo.py hands --states DIR_OR_GLOB... --out reports/avatar_v3_hands_in_frame.json
    avatar_v3_demo.py upload --work-dir DIR --prefix renders/avatar-v3-2027-01-01

``run``, per sentence (one at a time, under ``nice``):
1. ``rc_translate.py translate "<sentence>" --config rc0 --require-switch --no-render --state-out <id>/rc0/avatar.state.npz``:
   RC0 (today's configuration) composes the state; then ``--from-state`` that state renders it on RC0's avatar
   (``render_avatar.py``, digest 5ea19db3, unchanged);
2. ``render_avatar_v3.py --state <id>/rc0/avatar.state.npz --quality Q``: the SAME state on avatar v3;
3. the two videos side by side (RC0 left, v3 right, labelled), frame for frame on the state's clock, plus a
   four-frame contact sheet; wall-clock seconds of each step go into ``<id>/timing.json``.
``hands``: for each state, are both hands wholly inside each avatar's fixed picture on every frame? Both avatars pose
the state by their own production path (RC0: fill, FILTER_V1, MakeHuman retarget, collision correction, as
``render_avatar.py``; v3: as ``render_avatar_v3.py``) and the 42 hand landmarks (21 per hand: wrist, joint heads,
fingertips) and every hand-mesh vertex are projected through that avatar's fixed camera (``render_avatar.frame`` /
``render_avatar_v3.frame``). RC0's fingertip landmark is its oracle's (0.2 units along the last bone), v3's the mesh tip.
Sentences come only from ``scripts/rc0_demo.py``'s ``V1_PAIRS`` (written for the demo; checked against every corpus
by ``rc0_demo.py check-texts``). ``upload`` writes every file under ``<prefix>/<id>/`` and an ``INDEX.json`` (bytes,
SHA-256) at the prefix, write-once, re-read after writing (``render_avatar.archive_render``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
PY = sys.executable
LABELS = ("RC0 avatar (today)", "Avatar v3 (opt-in, not adopted)")


def _run(cmd: list, log: Path) -> float:
    t = time.perf_counter()
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    done = subprocess.run(["nice", "-n", "10", *cmd], capture_output=True, text=True, env=env, cwd=str(ROOT))
    log.write_text(done.stdout + "\n--- stderr ---\n" + done.stderr)
    if done.returncode:
        raise SystemExit(f"failed ({done.returncode}): {' '.join(cmd[:4])} ... see {log}")
    return time.perf_counter() - t


def read_video(path: Path):
    import av
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def side_by_side(left_path: Path, right_path: Path, clock, out: Path, sheet: Path) -> dict:
    import numpy as np
    from PIL import Image, ImageDraw
    from signtranslator.generation.stream_render import encode_timestamped_video, verify_timestamped_video
    a, b = read_video(left_path), read_video(right_path)
    if len(a) != len(b) or len(a) != len(clock):
        raise SystemExit(f"frame counts differ: RC0 {len(a)}, v3 {len(b)}, clock {len(clock)}")
    h = 768
    frames = []
    for fa, fb in zip(a, b):
        ia = Image.fromarray(fa).resize((h * fa.shape[1] // fa.shape[0], h))
        ib = Image.fromarray(fb).resize((h * fb.shape[1] // fb.shape[0], h))
        canvas = Image.new("RGB", (ia.width + ib.width, h + 40), (20, 20, 24))
        canvas.paste(ia, (0, 40))
        canvas.paste(ib, (ia.width, 40))
        d = ImageDraw.Draw(canvas)
        d.text((12, 12), LABELS[0], fill=(235, 235, 235))
        d.text((ia.width + 12, 12), LABELS[1], fill=(235, 235, 235))
        frames.append(np.asarray(canvas))
    encode_timestamped_video(frames, clock, out, quality="constant")
    verified = verify_timestamped_video(out, clock)
    picks = [int(round(x)) for x in np.linspace(len(frames) * .15, len(frames) * .85, 4)]
    tiles = [Image.fromarray(frames[i]).resize((frames[i].shape[1] // 2, frames[i].shape[0] // 2)) for i in picks]
    s = Image.new("RGB", (tiles[0].width * 2, tiles[0].height * 2))
    for k, t in enumerate(tiles):
        s.paste(t, ((k % 2) * t.width, (k // 2) * t.height))
    s.save(sheet)
    return dict(frames=len(frames), max_clock_error_seconds=verified["max_clock_error_seconds"], sheet_frames=picks)


def cmd_run(args) -> int:
    import numpy as np
    from rc0_demo import V1_PAIRS
    pairs = dict(V1_PAIRS)
    ids = args.ids.split(",") if args.ids else list(pairs)
    work = Path(args.work_dir)
    for i in ids:
        d = work / i
        (d / "rc0").mkdir(parents=True, exist_ok=True)
        timing = {}
        state = d / "rc0" / "avatar.state.npz"
        if not state.exists():                        # RC0 composes the state (no render)
            timing["rc0_compose_s"] = _run(
                [PY, "scripts/rc_translate.py", "translate", pairs[i], "--config", "rc0", "--require-switch",
                 "--no-render", "--state-out", str(state)], d / "rc0" / "state.log")
        if not (d / "rc0" / "avatar.mp4").exists():   # RC0's avatar renders exactly that state
            sha = hashlib.sha256(state.read_bytes()).hexdigest()
            timing["rc0_render_s"] = _run(
                [PY, "scripts/rc_translate.py", "translate", "--from-state", str(state), "--sha256", sha,
                 "--out", str(d / "rc0" / "avatar.mp4"), "--state-out", str(d / "rc0" / "render.state.npz")],
                d / "rc0" / "run.log")
        v3 = d / f"v3-{args.quality}"
        if not (v3 / "avatar.mp4").exists():
            timing[f"v3_{args.quality}_render_s"] = _run(
                [PY, "scripts/render_avatar_v3.py", "--state", str(state), "--out-dir", str(v3), "--allow-inferred",
                 "--quality", args.quality], d / f"v3-{args.quality}.log")
            for sub in ("frames", "rerender", "mirror-probe/frames"):
                p = v3 / sub
                if p.exists():
                    import shutil
                    shutil.rmtree(p)
        with np.load(state, allow_pickle=False) as z:
            clock = np.asarray(z["timestamps"], dtype=np.float64)
        sbs = side_by_side(d / "rc0" / "avatar.mp4", v3 / "avatar.mp4", clock, d / f"side_by_side-{args.quality}.mp4",
                           d / f"side_by_side-{args.quality}.png")
        record = json.loads((v3 / "verification.json").read_text())
        timing.update(v3_timings=record["timings"], frames=record["frames"], seconds_of_signing=float(clock[-1] - clock[0]))
        old = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else {}
        old.update(timing)
        (d / "timing.json").write_text(json.dumps(dict(old, sentence=pairs[i], side_by_side=sbs,
                                                       v3_acceptance=record["acceptance"]["passed"],
                                                       v3_mirror=record["acceptance"]["mirror"],
                                                       v3_hands_in_frame=record["hands_in_frame"]), indent=1))
        print(i, json.dumps({k: v for k, v in old.items() if k.endswith("_s")}), flush=True)
    return 0


def rc0_hands(av, state, resolution: int = 768) -> dict:
    """RC0: per side, frames where a landmark / a hand vertex leaves render_avatar.py's fixed frame."""
    import numpy as np
    import torch
    import render_avatar as ra
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_v3.hands import in_frame
    motion, _ = av.motion(state)
    g = forward_kinematics(av.rig, motion.local_rotations)
    centre, span = ra.frame()
    proj = lambda p: ra.project(p, centre, span, resolution)                               # noqa: E731
    dominant = av.rig.weights.numpy().argmax(1)
    out = {}
    for side, s in (("left", "L"), ("right", "R")):
        hand_bones = [i for i, n in enumerate(av.rig.bone_names) if n.endswith(f".{s}") and n.startswith(("wrist", "finger", "metacarpal"))]
        verts = np.flatnonzero(np.isin(dominant, hand_bones))
        posed = np.stack([av.rig.pose(torch.from_numpy(np.ascontiguousarray(motion.local_rotations[t]))).vertices.numpy()[verts]
                          for t in range(len(g))])
        lm = in_frame(av.hand_points(g, side.capitalize()), proj, (resolution, resolution))
        vx = in_frame(posed, proj, (resolution, resolution))
        out[side] = dict(frames=int(len(lm)), frames_landmark_outside=int((~lm).sum()), frames_vertex_outside=int((~vx).sum()))
    return out


def cmd_hands(args) -> int:
    import glob
    import hashlib
    import fingerspelling_render_transfer as T
    import render_avatar_v3 as rv
    from avatar_v3_render_transfer import V3Avatar
    from signtranslator.pose.multichannel import MultichannelMotion
    paths = sorted({Path(p) for pattern in args.states for p in glob.glob(pattern)})
    rc0, v3 = T.Avatar(), V3Avatar()
    rows = {}
    for p in paths:
        state = MultichannelMotion.load(p, expected_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        m, _ = v3.motion(state)
        g, parts = rv.pose_frames(v3.rig, m.local_rotations, m.shape_names, m.shape_weights)
        rows[p.parent.parent.name if p.parent.name == "rc0" else p.stem] = dict(
            state_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), rc0=rc0_hands(rc0, state),
            v3=rv.hands_in_frame(v3.rig, parts, g, 768))
        print(p, json.dumps(rows[list(rows)[-1]]), flush=True)
    total = {arm: dict(frames=sum(r[arm]["left"]["frames"] for r in rows.values()),
                       frames_any_landmark_outside=sum(max(r[arm]["left"]["frames_landmark_outside"], 0) +
                                                        r[arm]["right"]["frames_landmark_outside"] for r in rows.values()),
                       clips_with_a_landmark_outside=sum(bool(r[arm]["left"]["frames_landmark_outside"] or
                                                              r[arm]["right"]["frames_landmark_outside"]) for r in rows.values()))
             for arm in ("rc0", "v3")}
    out = dict(rule="per frame, all 21 landmarks of each hand (42) inside the avatar's fixed picture; also every hand "
                    "vertex; frames_any_landmark_outside sums the two sides' outside frames",
               rc0_frame=dict(centre=list(__import__("render_avatar").RENDER_SETTINGS["frame_centre"]),
                              span=__import__("render_avatar").RENDER_SETTINGS["frame_span"]),
               v3_frame=dict(centre=list(rv.RENDER_SETTINGS["frame_centre"]), span=rv.RENDER_SETTINGS["frame_span"]),
               totals=total, clips=rows)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(total, indent=1))
    return 0


def cmd_upload(args) -> int:
    import render_avatar as ra
    sys.path.insert(0, str(ROOT / "scripts"))
    from train_text_to_motion import make_store
    store = make_store("r2")
    work = Path(args.work_dir)
    summary = ra.archive_render(store, args.prefix, work, dict(
        kind="avatar-v3 side-by-side demo", sentences="docs/RC0_DEMO.md v1-01..v1-10 (written for the demo)",
        left="RC0 avatar (render_avatar.py, digest 5ea19db3), RC0 configuration (rc_translate --config rc0)",
        right="avatar v3 (render_avatar_v3.py), the same state", adopted=False,
        note="development demo; no Deaf reader has judged these videos"))
    print(json.dumps(summary))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--work-dir", required=True)
    r.add_argument("--ids")
    r.add_argument("--quality", choices=("bulk", "demo"), default="bulk")
    h = sub.add_parser("hands")
    h.add_argument("--states", nargs="+", required=True)
    h.add_argument("--out", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--work-dir", required=True)
    u.add_argument("--prefix", required=True)
    args = p.parse_args(argv)
    return dict(run=cmd_run, hands=cmd_hands, upload=cmd_upload)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
