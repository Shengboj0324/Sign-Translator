"""Before/after demo renders of generated words with the hand-transfer fix (DEVELOPMENT; visual check only).

    hand_transfer_demo.py --words-json FILE --work-dir DIR [--n 3] [--variant V4]

Picks the ``n`` generated RC0 v4 words with the largest production thumb displacement from ``--words-json`` (the
``generated`` output of hand_transfer_diag.py), renders each twice through the product camera (render_avatar's
default framing, 768 px): today's transfer and the fix; writes both, a side-by-side video and a hand close-up sheet,
and archives everything to R2 ``renders/hand-transfer-dev/<word>/`` with INDEX.json (render_avatar.archive_render).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def render(av, retargeted, out_dir: Path, blender: Path, times, resolution: int = 768) -> None:
    from render_avatar import pose_and_bundle, read_png, run_blender
    from signtranslator.generation.stream_render import encode_timestamped_video
    out_dir.mkdir(parents=True, exist_ok=False)
    pose_and_bundle(av.rig, retargeted, av.attachments, out_dir / "bundle.npz",
                    deleted_vertices=av.wardrobe.body_deleted_vertices, skin_uvs=av.uvs,
                    skin_texture=av.wardrobe.skin_texture, extra=dict(source="hand-transfer demo (development)"))
    run_blender(blender, out_dir / "bundle.npz", out_dir / "frames", resolution, out_dir / "blender.log")
    images = [read_png(out_dir / "frames" / f"frame-{i:06d}.png") for i in range(len(times))]
    encode_timestamped_video(images, np.asarray(times, dtype=np.float64) - float(times[0]), out_dir / "avatar.mp4",
                             quality="constant")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--words-json", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--variant", default="V4")
    ap.add_argument("--sides", default="Right,Left")
    ap.add_argument("--prefix", default="renders/hand-transfer-dev-v2")
    ap.add_argument("--words")
    ap.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    args = ap.parse_args(argv)
    import hashlib
    import fingerspelling_l1 as L1
    import hand_transfer_diag as D
    from render_avatar import archive_render, read_png
    from signtranslator.avatar_render import hand_transfer as HT
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation.stream_render import encode_timestamped_video
    from signtranslator.pose.multichannel import MultichannelMotion
    gen = json.loads(Path(args.words_json).read_text())["generated"]
    picks = args.words.split(",") if args.words else sorted(gen, key=lambda w: -gen[w]["production"]["thumb"])[: args.n]
    store = L1.r2_store()
    av, _ = D._avatar()
    states = {w: (p, sha) for w, p, sha in D.cache_states(store, list(D.RC0_V4_CACHES), 0, Path(args.work_dir) / "states",
                                                       only=picks)}
    index = {}
    for word in picks:
        path, sha = states[word]
        state = MultichannelMotion.load(path, expected_sha256=sha)
        filled, _ = fill_gaps(state)
        base = retarget_state(av.rig, av.binding, filter_state(filled, FILTER_V1), allow_inferred=True,
                              face_units=av.face_units)
        fixed = base
        for side in args.sides.split(","):
            fixed = HT.compensate_hand(av.rig, fixed, D.palm_model(), D.bone_ratios(), side=side, **D.VARIANTS[args.variant])
        slug = "".join(ch if ch.isalnum() else "-" for ch in word)
        root = Path(args.work_dir) / slug
        times = np.asarray(state.timestamps, dtype=np.float64)
        for tag, motion in (("today", base), (f"fix-{args.variant}", fixed)):
            m, _ = apply_correction(av.rig, av.field, motion)
            render(av, m, root / tag, Path(args.blender), times)
        a = [read_png(root / "today" / "frames" / f"frame-{i:06d}.png") for i in range(len(times))]
        b = [read_png(root / f"fix-{args.variant}" / "frames" / f"frame-{i:06d}.png") for i in range(len(times))]
        encode_timestamped_video([np.concatenate([x, y], axis=1) for x, y in zip(a, b)], times - times[0],
                                 root / "side-by-side.mp4", quality="constant")
        (root / "record.json").write_text(json.dumps(dict(word=word, state_sha256=sha, variant=args.variant, sides=args.sides,
                                                          variant_options=D.VARIANTS[args.variant],
                                                          palm_model_sha256=D.palm_model().sha256(),
                                                          thumb_displacement=gen[word]), indent=1, default=float) + "\n")
        res = archive_render(store, f"{args.prefix}/{slug}", root,
                             dict(word=word, state_sha256=sha, variant=args.variant, development=True))
        index[word] = dict(prefix=f"{args.prefix}/{slug}", files=res["files"], bytes=res["bytes"])
        print(word, res, flush=True)
    L1.put_or_fail(store, f"{args.prefix}/INDEX.json",
                   json.dumps(dict(words=index, variant=args.variant, note="development before/after renders; "
                                   "today = production transfer, fix = hand_transfer.compensate_hand"),
                              indent=1, sort_keys=True).encode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
