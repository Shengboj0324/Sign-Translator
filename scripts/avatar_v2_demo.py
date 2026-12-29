"""Avatar v2 before/after demo renders with mesh smoke checks (DEVELOPMENT; visual check; Mac; no GPU).

    avatar_v2_demo.py --work-dir DIR [--words children,later,guitar] [--clips 3] [--fit d3]
                      [--prefix renders/hand-redesign-v2] [--split-dir DIR] [--no-archive]

Items: generated RC0 v4 words (their cached states) and real DEVELOPMENT clips (the first rt-v2 gate clips, whose
persons are development persons). Each item is rendered through the product camera (render_avatar's fixed front
framing, 768 px) in four arms:
- ``v1-today``: today's rig, production transfer;
- ``v1-V4``: today's rig with V4;
- ``v2-plain``: the v2 hand rig, direction copy;
- ``v2-<fit>``: the v2 hand rig with the hand fit (``render_avatar_v2.fit_hands``).
Per item: each arm's frames and video, a 2x2 grid video, a right-hand close-up sheet (rows = arms), and
``checks.json``: per arm, the hand mesh's face-area ratios against rest (share of faces collapsing below 0.3 or
stretching above 2.5, any frame), the worst edge stretch, and ``hand_transfer_test.anatomy_report`` on the posed
joints (finger-finger collisions, limit violations). Archived to private R2 ``<prefix>/<item>/`` with INDEX.json
(``render_avatar.archive_render``) and ``<prefix>/INDEX.json`` over all items.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "reports" / "avatar_v2_hand_rig.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


class Avatar:
    """Everything a render needs, for today's rig (v1) or the v2 hand rig (the loaders as render_avatar uses them)."""

    def __init__(self, version: str):
        from render_avatar import INTAKE
        from signtranslator.avatar_render.collision import build_field
        from signtranslator.avatar_render.makehuman import load_makehuman_rig
        from signtranslator.avatar_render.makehuman_eyes import load_makehuman_eyes
        from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
        from signtranslator.avatar_render.makehuman_mouth import load_makehuman_mouth
        from signtranslator.avatar_render.makehuman_wardrobe import body_corner_uvs, load_wardrobe
        from signtranslator.avatar_render.retarget import build_retarget_binding
        rig = load_makehuman_rig(INTAKE / "makehuman")
        self.info = None
        if version == "v2":
            import avatar_v2_build as B
            rig, self.info = B.load_v2(rig)
        self.version, self.rig = version, rig
        self.face_units = load_makehuman_face_units(INTAKE / "makehuman-face", rig)
        self.wardrobe = load_wardrobe(INTAKE / "makehuman-system-assets", rig)
        self.attachments = {"eyes": load_makehuman_eyes(INTAKE / "makehuman-eyes", rig),
                            **load_makehuman_mouth(INTAKE / "makehuman-mouth", rig), **self.wardrobe.attachments}
        self.binding = build_retarget_binding(rig)
        self.field = build_field(rig, drawn=self.wardrobe.attachments)
        self.uvs = lambda keep: body_corner_uvs(INTAKE / "makehuman", rig, keep)

    def hand_points(self, g, side: str = "Right", oracle_tips: bool = False) -> np.ndarray:
        from signtranslator.avatar_v2.hand_rig import tip_lengths
        from signtranslator.hand_transfer.anatomical import HandSkeleton
        sk = HandSkeleton.from_rig(self.rig, side)
        if self.info is not None and not oracle_tips:
            sk.tip = tip_lengths(self.info, side)
        ids = [sk.rig_index[n] for n in sk.names]
        gh = g[:, ids]
        return sk.points(gh[:, :, :3, :3], gh[:, :, :3, 3])


def motions(v1: Avatar, v2: Avatar, state, fit: str) -> dict:
    """arm -> (avatar, corrected retargeted motion)."""
    import render_avatar_v2 as RV
    from render_avatar_ht import compensate
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.retarget import retarget_state
    filled, _ = fill_gaps(state)
    filtered = filter_state(filled, FILTER_V1)
    m1 = retarget_state(v1.rig, v1.binding, filtered, allow_inferred=True, face_units=v1.face_units)
    m2 = retarget_state(v2.rig, v2.binding, filtered, allow_inferred=True, face_units=v2.face_units)
    RV._STATE["info"] = v2.info
    arms = {"v1-today": (v1, m1), "v1-V4": (v1, compensate(v1.rig, m1, "v4")), "v2-plain": (v2, m2),
            f"v2-{fit}": (v2, RV.fit_hands(v2.rig, m2, fit))}
    return {k: (av, apply_correction(av.rig, av.field, m)[0]) for k, (av, m) in arms.items()}


def mesh_checks(av: Avatar, motion, select_from=None) -> dict:
    """The mesh check's statistics (``avatar_v2_mesh_check.stretch_stats``: same faces, edges, flips) for one arm;
    ``select_from``: the weights choosing the face set (today's, for every arm)."""
    import avatar_v2_mesh_check as MC
    return MC.stretch_stats(av, *MC.posed(av, motion), MC.hand_geometry(av, select_from=select_from))


def close_up_sheet(paths: dict, points: dict, times_n: int, out: Path, cols: int = 8, size: int = 192) -> None:
    """Rows = arms, columns = evenly spaced frames: a square crop around the right hand's projected joints."""
    from PIL import Image
    from render_avatar import frame, project
    centre, span = frame()
    frames = np.linspace(0, times_n - 1, cols).round().astype(int)
    sheet = Image.new("RGB", (cols * size, len(paths) * size), (0, 0, 0))
    for r, (arm, folder) in enumerate(paths.items()):
        for c, t in enumerate(frames):
            img = Image.open(folder / "frames" / f"frame-{t:06d}.png").convert("RGB")
            px = project(points[arm][t], centre, span, img.width)
            lo, hi = px.min(0), px.max(0)
            half = max(hi - lo) / 2 * 1.5 + 8
            cx, cy = (lo + hi) / 2
            box = tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
            sheet.paste(img.crop(box).resize((size, size)), (c * size, r * size))
    sheet.save(out)


def render_item(name: str, state, v1: Avatar, v2: Avatar, fit: str, root: Path, blender: Path) -> dict:
    import hand_transfer_test as HTT
    from hand_transfer_demo import render
    from render_avatar import read_png
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.generation.stream_render import encode_timestamped_video
    times = np.asarray(state.timestamps, dtype=np.float64)
    arms = motions(v1, v2, state, fit)
    checks, paths, points = {}, {}, {}
    for arm, (av, m) in arms.items():
        folder = root / arm
        render(av, m, folder, blender, times)
        g = forward_kinematics(av.rig, m.local_rotations)
        pts = av.hand_points(g)
        # anatomy (collisions, limits) on the rig's joints with the oracle's 0.2 dm tips for every rig: comparable
        joints = av.hand_points(g, oracle_tips=True)
        rest_joints = av.hand_points(forward_kinematics(av.rig, np.tile(np.eye(3), (1, len(av.rig.bone_names), 1, 1))),
                                     oracle_tips=True)[0]
        checks[arm] = dict(mesh=mesh_checks(av, m, v1.rig.weights.numpy()),
                           anatomy=HTT.anatomy_report(joints, rest_joints))
        paths[arm], points[arm] = folder, pts
    frames = {arm: [read_png(paths[arm] / "frames" / f"frame-{i:06d}.png") for i in range(len(times))] for arm in arms}
    keys = list(arms)
    grid = [np.concatenate([np.concatenate([frames[keys[0]][i], frames[keys[1]][i]], 1),
                            np.concatenate([frames[keys[2]][i], frames[keys[3]][i]], 1)], 0) for i in range(len(times))]
    encode_timestamped_video(grid, times - times[0], root / "grid-2x2.mp4", quality="constant")
    close_up_sheet(paths, points, len(times), root / "right-hand-close-ups.png")
    (root / "checks.json").write_text(json.dumps(dict(item=name, arms=keys, checks=checks), indent=1) + "\n")
    return checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--words", default="children,later,guitar")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--split-dir")
    ap.add_argument("--fit", default="d3c")
    ap.add_argument("--prefix", default="renders/hand-redesign-v2")
    ap.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    ap.add_argument("--no-archive", action="store_true")
    args = ap.parse_args(argv)
    import dataclasses
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    import hand_transfer_diag as D
    import render_avatar_v2 as RV
    from render_avatar import archive_render
    from signtranslator.pose.multichannel import MultichannelMotion
    work = Path(args.work_dir)
    store = L1.r2_store()
    v1, v2 = Avatar("v1"), Avatar("v2")
    items = []
    words = [w for w in args.words.split(",") if w]
    if words:
        for w, path, sha in D.cache_states(store, list(D.RC0_V4_CACHES), 0, work / "states", only=words):
            state = MultichannelMotion.load(path, expected_sha256=sha)
            items.append((f"word-{w}", state, dict(word=w, state_sha256=sha)))
    if args.clips:
        T.configure("v2")
        c, names, _ = T.corpus(Path(args.split_dir))
        for item in json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]:
            e = T.find(c, names, item)
            rec, pose, left, right = c.shards[e.shard].clip(e.clip)
            times = c.shards[e.shard].times(e.clip)
            state, _ = T.source_state(dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right),
                                      np.asarray(times), "demo")
            items.append((f"devclip-{e.shard}-{e.clip}", state, dict(development_clip=f"{e.shard}:{e.clip}",
                                                                     person="development (rt-v2 gate)")))
    index = {}
    for name, state, fields in items:
        root = work / name
        checks = render_item(name, state, v1, v2, args.fit, root, Path(args.blender))
        print(name, json.dumps({a: dict(c["mesh"], collisions=c["anatomy"]["collision_share"])
                                for a, c in checks.items()}), flush=True)
        if not args.no_archive:
            res = archive_render(store, f"{args.prefix}/{name}", root,
                                 dict(fields, fit=args.fit, fit_options=dataclasses.asdict(RV.fit_options(args.fit)),
                                      development=True,
                                      v2_build=json.loads(RECORD.read_text())["built"]))
            index[name] = dict(prefix=f"{args.prefix}/{name}", files=res["files"], bytes=res["bytes"])
    if not args.no_archive and index:
        L1.put_or_fail(store, f"{args.prefix}/INDEX.json", json.dumps(dict(
            items=index, fit=args.fit, fit_options=dataclasses.asdict(RV.fit_options(args.fit)),
            arms=["v1-today", "v1-V4", "v2-plain", f"v2-{args.fit}"],
            note="development before/after renders of the avatar v2 hand rig (docs/research/hand_redesign.md)"),
            indent=1, sort_keys=True).encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
