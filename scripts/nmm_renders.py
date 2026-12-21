"""Before/after avatar renders of the non-manual marker layer (``signtranslator/grammar/nmm_layer.py``, reports/nmm_layer.md).

Input: composed states and their records from the release candidate's entry point (``scripts/rc_translate.py translate TEXT
--no-render --state-out sN.state.npz --record sN.json``, branch ``integration-post-w5``); each record holds the text, the
selection rows, the plan words and the frame plan. Nothing here composes.

    nmm_renders.py prepare --inputs DIR --ids s1,s2,... --work DIR     the layer on each state: after.state.npz,
                                                                       brow_baseline.json, nmm.json
    nmm_renders.py render --work DIR [--id sN]                         render_avatar.py, before (defaults) then after
                                                                       (--face-baseline-file), one at a time, nice;
                                                                       a small contact sheet of each
    nmm_renders.py upload --work DIR --prefix KEY                      every file, write-once, INDEX.json per folder

Both renders take ``--face-baseline-file brow_baseline.json``: the before state's own brow medians, which are the layer's
input face, so the before render draws exactly the renderer's default and both renders share one full settings hash (as
``rc_translate.py --explicit-face-baseline`` does for a layer-off rater arm). The pair differs only by its state. Sentences are new or D20 non-rater rows; no
How2Sign test clip, C20, reserve or rater-draw sentence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
MIN_FREE_GB = 40.


def load(path: Path, sha: str):
    from signtranslator.pose.multichannel import MultichannelMotion
    return MultichannelMotion.load(path, expected_sha256=sha)


def prepare(inputs: Path, ids: list[str], work: Path) -> None:
    from signtranslator.grammar.nmm_layer import apply_nmm
    for i in ids:
        rec = json.loads((inputs / f"{i}.json").read_text())
        state = load(inputs / f"{i}.state.npz", rec["state"]["sha256"])
        p = rec["plan"]
        plan = dict(lead=0, trail=0, cores=p["cores"], gaps=p["gaps"])     # the sign-fitted plan has no lead or trail
        if sum(p["cores"]) + sum(p["gaps"]) != len(state.timestamps):
            raise SystemExit(f"{i}: the record's plan is not the state's frames")
        out, info = apply_nmm(state, plan, rec["text"], rec["selection"]["rows"], rec["selection"]["entries"])
        d = work / i
        d.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(inputs / f"{i}.state.npz", d / "before.state.npz")
        shutil.copyfile(inputs / f"{i}.json", d / "rc_record.json")
        sha = out.save(d / "after.state.npz")
        from signtranslator.grammar.nmm_layer import brow_baseline
        (d / "brow_baseline.json").write_text(json.dumps(brow_baseline(state), indent=1, sort_keys=True) + "\n")
        (d / "nmm.json").write_text(json.dumps(dict(id=i, text=rec["text"], before_sha256=rec["state"]["sha256"],
                                                    after_sha256=sha, layer=info), indent=1, default=float) + "\n")
        print(i, rec["text"], [(m["marker"], m["words"], m["frames"]) for m in info["markers"]], flush=True)


def contact_sheet(video: Path, out: Path, frames: int = 4, height: int = 192) -> None:
    import av
    from PIL import Image
    with av.open(str(video)) as c:
        images = [f.to_image() for f in c.decode(video=0)]
    picks = [images[round(k * (len(images) - 1) / (frames - 1))] for k in range(frames)] if len(images) >= frames else images
    w = round(picks[0].width * height / picks[0].height)
    sheet = Image.new("RGB", (w * len(picks), height))
    for k, im in enumerate(picks):
        sheet.paste(im.resize((w, height)), (k * w, 0))
    sheet.save(out, optimize=True)


def render_one(d: Path, which: str) -> None:
    out = d / which
    if (out / "avatar.mp4").exists():
        print(f"{d.name} {which}: done already", flush=True)
        return
    if shutil.disk_usage(d).free / 2 ** 30 < MIN_FREE_GB:
        raise SystemExit(f"under {MIN_FREE_GB} GB free: stopping before {d.name} {which}")
    state = d / f"{which}.state.npz"
    cmd = ["nice", "-n", "10", sys.executable, str(ROOT / "scripts" / "render_avatar.py"), "--state", str(state), "--sha256",
           hashlib.sha256(state.read_bytes()).hexdigest(), "--out-dir", str(out), "--resolution", "768", "--allow-inferred"]
    cmd += ["--face-baseline-file", str(d / "brow_baseline.json")]     # both: one settings-hash form for every arm
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    done = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{d.name} {which}: render failed\n{done.stderr[-3000:]}")
    contact_sheet(out / "avatar.mp4", d / f"{which}_preview.png")
    print(f"{d.name} {which}: rendered", flush=True)


def upload(work: Path, prefix: str) -> None:
    from render_avatar import archive_render
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    for d in sorted(p for p in work.iterdir() if p.is_dir()):
        meta = json.loads((d / "nmm.json").read_text())
        print(json.dumps(archive_render(store, f"{prefix.rstrip('/')}/{d.name}", d,
                                        dict(id=d.name, text=meta["text"], kind="nmm-layer-before-after"))), flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--work", type=Path, required=True)
    r = sub.add_parser("render")
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--id")
    u = sub.add_parser("upload")
    u.add_argument("--work", type=Path, required=True)
    u.add_argument("--prefix", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.inputs, args.ids.split(","), args.work)
    elif args.command == "render":
        for d in sorted(p for p in args.work.iterdir() if p.is_dir() and (not args.id or p.name == args.id)):
            for which in ("before", "after"):
                render_one(d, which)
    else:
        upload(args.work, args.prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
