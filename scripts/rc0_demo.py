"""RC0 demo set: choose it by a fixed rule, render it one sentence at a time, store it write-once.

    rc0_demo.py select --out configs/rc0/demo_set.json        (reads D20 and the rater export's index; no clip)
    rc0_demo.py render --set configs/rc0/demo_set.json --dir DIR [--only ID]
    rc0_demo.py upload --set configs/rc0/demo_set.json --dir DIR
    rc0_demo.py check-texts                                     (RC0 v1 pairs: no demo text in How2Sign or FLORES)

**The rule, fixed before any demo render** (docs/RC0_DEMO.md):
- six How2Sign val sentences from D20 by ``random.Random(SEED).sample``, among D20's rows outside the rater draw (the
  260 rows of ``rater-read-1-d20``, by clip and by normalised text), outside the README's six demo sentences, with 4 to
  10 tokens and at least one word the r10 vocabulary selects. D20 is drawn from How2Sign val, signer groups c01, c03 and
  c05 only (``round20_lib.validation_pool``), so no row is How2Sign test or signer c00; C20 and the reserve were drawn
  after D20, without D20's clips or texts (``round20_lib.draw_sets``), so no D20 row is in either. Neither C20's list
  nor the reserve is opened here;
- two new everyday sentences (``NEW``), written for this set, checked only against D20's and the draw's texts.

**render** runs ``rc_translate.py`` (the official configuration) for each sentence in turn, under ``nice``, after
checking that more than ``MIN_FREE_GB`` of disk is free; each render keeps its PNG frames for the store and writes a
small contact sheet. **upload** stores every sentence's render folder, video, state and record under
``PREFIX/<id>/`` (``render_avatar.archive_render``: written once, an existing different object refused), then
``PREFIX/INDEX.json``; nothing is written outside ``PREFIX``.

**check-texts** (RC0 v1, docs/RC0_DEMO.md): fails closed (exit 2) if any of ``V1_PAIRS``' sentences has the normalised text
key (``round20_lib.text_key``) of any caption in How2Sign's train, val or test CSVs (original and re-aligned, every signer:
this covers D20, C20, the reserve and the rater draw without opening their lists) or of any 2M-Flores-ASL / FLORES-200
sentence (dev, the stacked read's source, and devtest). A missing source, a missing column or an empty source also
fails. It prints only match or no match per demo id: no source text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/rc0-demo"
D20 = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/d20.json",
       "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe")
README_DEMO = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/readme-demo-2026-11-01/index.json",
               "979351628f74e512e9694d54d92afa8c338cde394ac143dbdbebb82013933954")
DRAW_ROWS = 260
SEED = 20270103
PICK = 6
TOKENS = (4, 10)
MIN_FREE_GB = 40.
NEW = ("Thank you for helping me today.", "Where can I buy a train ticket?")
#: RC0 v1 before/after pairs (docs/RC0_DEMO.md): written for the demo on 2026-12-23, except v1-04 (``NEW[1]``)
V1_PAIRS = (("v1-01", "I don't have any money."), ("v1-02", "Please don't touch the stove."),
            ("v1-03", "She can't come to the party tonight."), ("v1-04", "Where can I buy a train ticket?"),
            ("v1-05", "Is the store open on Sunday?"), ("v1-06", "I need 3 apples."),
            ("v1-07", "The bus leaves at 7 o'clock."), ("v1-08", "We will have to wait for an hour."),
            ("v1-09", "Why don't you sit down?"), ("v1-10", "My brother lives in Chicago."))
H2S_PUBLIC = "acquisition/2026-10-17-v1/how2sign-public"
FLORES = "acquisition/2026-10-30-v1/2m-flores-asl/files/data"
#: (key, delimiter, column) of every text source check-texts compares against
TEXT_SOURCES = tuple((f"{H2S_PUBLIC}/how2sign{r}_{p}.csv", "\t", "SENTENCE") for r in ("", "_realigned")
                     for p in ("train", "val", "test")) + \
    tuple((f"{FLORES}/{s}/metadata.csv", ",", "sentence") for s in ("dev", "devtest"))
WHY_D20 = ("How2Sign val, D20 (signer groups c01/c03/c05: not c00, not test); not one of the rater draw's 260 rows "
           "(clip or text); D20 is disjoint from C20 and the reserve in clips and texts")
WHY_NEW = ("written for this demo on 2026-12-21, not from any corpus, so in no test partition, C20 or reserve; its text "
           "matches no D20 sentence and no rater-draw row")


def select(store, bundle: dict) -> dict:
    from round20_lib import text_key
    import rc_translate as rc
    d20 = rc.pinned_json(store, *D20)
    export = rc.pinned_json(store, *rc.EXPORT_INDEX)
    if export["sentence_set"]["sha256"] != D20[1]:
        raise SystemExit("the rater export was drawn from another D20")
    draw_signs = {r["sign"] for r in export["states"]}
    draw_texts = {text_key(r["text"]) for r in export["states"]}
    if len(draw_signs) != DRAW_ROWS:
        raise SystemExit(f"the rater export lists {len(draw_signs)} sentences, not {DRAW_ROWS}")
    readme = {r["sign"] for r in rc.pinned_json(store, *README_DEMO)["states"]}
    if {r["signer_component"] for r in d20["records"]} - {"c01", "c03", "c05"}:
        raise SystemExit("D20 holds a signer group outside c01/c03/c05")
    eligible = []
    for r in d20["records"]:
        if r["sign"] in draw_signs or text_key(r["text"]) in draw_texts or r["sign"] in readme:
            continue
        n = len(text_key(r["text"]).split())
        if not TOKENS[0] <= n <= TOKENS[1] or not rc.plan_text(bundle, r["text"])["entries"]:
            continue
        eligible.append(r)
    picked = random.Random(SEED).sample(eligible, PICK)
    d20_texts = {text_key(r["text"]) for r in d20["records"]}
    rows = [dict(id=f"d20-{k + 1}", text=r["text"], source="How2Sign val (D20)", sign=r["sign"],
                 signer_component=r["signer_component"], why_allowed=WHY_D20) for k, r in enumerate(picked)]
    for k, text in enumerate(NEW):
        if text_key(text) in d20_texts or text_key(text) in draw_texts:
            raise SystemExit(f"{text!r} is a D20 or rater-draw sentence")
        rows.append(dict(id=f"new-{k + 1}", text=text, source="new everyday sentence", sign=None, signer_component=None,
                         why_allowed=WHY_NEW))
    return dict(kind="rc0-demo-set", rule=dict(seed=SEED, pick=PICK, tokens=list(TOKENS), d20=dict(key=D20[0], sha256=D20[1]),
                                              rater_export=dict(key=rc.EXPORT_INDEX[0], sha256=rc.EXPORT_INDEX[1]),
                                              eligible=len(eligible), excluded_readme=sorted(readme), new=list(NEW)),
                sentences=rows)


def source_keys(store, key: str, delimiter: str, column: str) -> set:
    """The normalised text keys of one source's ``column``; fails closed on a missing source, column or empty set."""
    import csv
    import io
    from round20_lib import text_key
    if not store.exists(key):
        raise SystemExit(f"check-texts: {key} is not stored: cannot check (fail closed)")
    csv.field_size_limit(1 << 24)
    rows = csv.DictReader(io.StringIO(store.get(key).decode("utf-8")), delimiter=delimiter)
    if column not in (rows.fieldnames or ()):
        raise SystemExit(f"check-texts: {key} has no {column} column (fail closed)")
    keys = {text_key(r[column]) for r in rows if r.get(column)}
    if not keys:
        raise SystemExit(f"check-texts: {key} holds no text (fail closed)")
    return keys


def check_texts(store, pairs=None, sources=None) -> dict:
    """{demo id: True if its text key matches any source's} (default: ``V1_PAIRS`` against ``TEXT_SOURCES``). Nothing
    else leaves this function."""
    from round20_lib import text_key
    pairs = V1_PAIRS if pairs is None else pairs
    sources = TEXT_SOURCES if sources is None else sources
    known = set()
    for key, delimiter, column in sources:
        known |= source_keys(store, key, delimiter, column)
    return {i: text_key(text) in known for i, text in pairs}


def contact_sheet(video: Path, out: Path, frames: int = 4, height: int = 192) -> None:
    import av
    from PIL import Image
    with av.open(str(video)) as c:
        images = [f.to_image() for f in c.decode(video=0)]
    picks = [images[round(i * (len(images) - 1) / (frames - 1))] for i in range(frames)] if len(images) >= frames else images
    w = round(picks[0].width * height / picks[0].height)
    sheet = Image.new("RGB", (w * len(picks), height))
    for k, im in enumerate(picks):
        sheet.paste(im.resize((w, height)), (k * w, 0))
    sheet.save(out, optimize=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2 ** 30


def render_set(demo: dict, directory: Path, only=None, work_dir=None, config=None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for row in demo["sentences"]:
        if only and row["id"] != only:
            continue
        out = directory / row["id"] / "avatar.mp4"
        if out.exists():
            print(f"{row['id']}: done already", flush=True)
            continue
        if free_gb(directory) < MIN_FREE_GB:
            raise SystemExit(f"{free_gb(directory):.1f} GB free: under {MIN_FREE_GB} GB, stopping before {row['id']}")
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["nice", "-n", "10", sys.executable, "-W", "ignore", str(ROOT / "scripts" / "rc_translate.py"), "translate",
               row["text"], "--out", str(out), "--record", str(out.parent / "record.json"),
               "--state-out", str(out.parent / "state.npz"), "--render-dir", str(out.parent / "render"), "--keep-frames"]
        if work_dir:
            cmd += ["--work-dir", str(work_dir)]
        if config:
            cmd += ["--config", str(config)]
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
        subprocess.run(cmd, check=True, env=env)
        contact_sheet(out, out.parent / "preview.png")
        print(f"{row['id']}: rendered", flush=True)


def upload_set(store, demo: dict, directory: Path) -> dict:
    """Every sentence's folder under ``PREFIX/<id>/`` (written once), then ``PREFIX/INDEX.json``."""
    from render_avatar import archive_render
    rows = []
    for row in demo["sentences"]:
        folder = directory / row["id"]
        record = json.loads((folder / "record.json").read_text())
        prefix = f"{PREFIX}/{row['id']}"
        if not prefix.startswith(PREFIX + "/"):
            raise SystemExit("refusing a key outside the demo prefix")
        stored = archive_render(store, prefix, folder, dict(kind="rc0-demo-item", id=row["id"], text=row["text"],
                                                          why_allowed=row["why_allowed"], config=record["config"]["name"]))
        rows.append(dict(id=row["id"], text=row["text"], source=row["source"], why_allowed=row["why_allowed"], prefix=prefix,
                         video_sha256=record["video"]["sha256"], state_sha256=record["state"]["sha256"],
                         record_sha256=hashlib.sha256((folder / "record.json").read_bytes()).hexdigest(),
                         files=stored["files"], bytes=stored["bytes"]))
    index = json.dumps(dict(kind="rc0-demo", demo_set=demo, items=rows), indent=1, sort_keys=True).encode()
    key = f"{PREFIX}/INDEX.json"
    if store.exists(key):
        if store.get(key) != index:
            raise SystemExit(f"{key} exists with other content: written once")
    else:
        store.put(key, index)
    return dict(index=key, sha256=hashlib.sha256(index).hexdigest(), items=rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("--only")
    u = sub.add_parser("upload")
    sub.add_parser("check-texts")
    for q in (r, u):
        q.add_argument("--set", required=True)
        q.add_argument("--dir", required=True, type=Path)
    for q in (s, r, u):
        q.add_argument("--work-dir", type=Path)
        q.add_argument("--config")
    args = p.parse_args(argv)
    from train_text_to_motion import make_store
    if args.command == "check-texts":
        matched = check_texts(make_store("r2"))
        for i, hit in matched.items():
            print(f"{i}: {'MATCH' if hit else 'no match'}", flush=True)
        return 2 if any(matched.values()) else 0
    if args.command == "select":
        import rc_translate as rc
        work = args.work_dir or rc.DEFAULT_WORK_DIR
        config, sha = rc.load_config(args.config or rc.DEFAULT_CONFIG)
        store = rc.open_store("r2", work)
        ns = argparse.Namespace(bundle=None, work_dir=work, store="r2")
        bundle, _ = rc.ensure_bundle(ns, config, sha, store)
        demo = select(store, bundle)
        with open(args.out, "x") as f:
            f.write(json.dumps(demo, indent=1) + "\n")
        print(args.out, flush=True)
    elif args.command == "render":
        render_set(json.loads(Path(args.set).read_text()), args.dir, args.only, args.work_dir, args.config)
    else:
        out = upload_set(make_store("r2"), json.loads(Path(args.set).read_text()), args.dir)
        print(json.dumps(dict(index=out["index"], sha256=out["sha256"], items=len(out["items"]))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
