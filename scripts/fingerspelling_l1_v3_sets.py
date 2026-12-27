"""L1 v3 negative sets and false-alarm gate sets: selection (metadata only) and build (extraction to private R2).

    fingerspelling_l1_v3_sets.py select --aslc-dir DIR --asllex CSV --how2sign-csv CSV --fold-plan JSON --out-dir DIR
    fingerspelling_l1_v3_sets.py build  --selection DIR --work-dir DIR --set NAME [--workers 4] [--limit N]

**Sources, licences, house rules.**
- **ASL Citizen** (`acquisition/2026-10-17-v1/asl-citizen-v1/ASL_Citizen.zip`; Microsoft Research licence: "non-commercial,
  non-revenue generating, research purposes"). Allowed by house rule for recognition/instrument use: research-only,
  internal, private R2; weights never published.
- **How2Sign** (`how2sign-public/train_rgb_front_clips.zip`; CC BY-NC 4.0). House rule (round-14 hygiene): train reads of
  signer components **c02 and c04 only** (never c00, never the test or validation signers). c02 -> training negatives,
  c04 -> the open-signing false-alarm REPORT.

**Selection (deterministic, metadata only):**
- ASL Citizen signers are split 80/20 by SHA-256(``ASLC_SALT`` + participant) -> ``train`` / ``gate`` participants.
- A clip is a **lexical negative** unless its ASL-LEX record is a fingerspelled loan sign, an initialized sign, or of
  lexical class Name, or its base gloss (trailing digits removed) is a single letter, holds ``#``, starts with ``FS``,
  or is a number word, or it has no ASL-LEX record. Initialized and Name signs of gate signers form a separate,
  flagged **letter-handshape** report subset (never trained on).
- Training: up to :data:`ASLC_TRAIN_N` clips of train participants, at most :data:`ASLC_PER_SIGNER` each (seeded).
- Gate: up to :data:`ASLC_GATE_N` lexical clips of gate participants, at most :data:`ASLC_PER_SIGNER_GATE` each, plus
  up to :data:`ASLC_LETTERSHAPE_N` letter-handshape clips.
- **Rest/transition segments** are cut at build time: the first and last :data:`REST_FRAMES` frames of each selected
  clip (rest -> lead-in, return -> rest), as separate items.
- How2Sign: sentences of the frozen fold plan's component (c02 or c04) that are in the realigned TRAIN csv and whose
  English passes :func:`no_name_or_number` (no digit, no capitalised word after the first, no acronym, no title); c02:
  up to :data:`H2S_TRAIN_N` (seeded); c04: all.

**Styles:** training negatives are extracted **swapped** (``swap_rb``: the positives' BGR-as-RGB pipeline); gate sets
are extracted **both** swapped and clean (the style-pair gate).

The selection lists (clip file names, sentence names) stay in private R2 (they name research-only items); the
repository holds counts and the lists' SHA-256 only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ASLC_SALT = "l1v3-aslc-signers-v1:"
ASLC_GATE_FRACTION = 0.20
ASLC_TRAIN_N, ASLC_PER_SIGNER = 10000, 300
ASLC_GATE_N, ASLC_PER_SIGNER_GATE, ASLC_LETTERSHAPE_N = 2000, 250, 400
H2S_TRAIN_N = 3000
REST_FRAMES = 15
SEED = 20261227
PREFIX = "acquisition/2026-10-17-v1/derived/l1v3-sets-v1"
ASLC_ZIP = "acquisition/2026-10-17-v1/asl-citizen-v1/ASL_Citizen.zip"
H2S_ZIP = "acquisition/2026-10-17-v1/how2sign-public/train_rgb_front_clips.zip"
NUMBER_WORDS = {"ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN", "ELEVEN",
                "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN", "SEVENTEEN", "EIGHTEEN", "NINETEEN", "TWENTY",
                "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY", "HUNDRED", "THOUSAND", "MILLION",
                "BILLION", "FIRST", "SECOND", "THIRD", "NUMBER", "HALF", "DOZEN"}
TITLES = {"mr", "mrs", "ms", "dr", "st", "jr", "sr"}


def gate_participant(pid: str) -> bool:
    h = int(hashlib.sha256((ASLC_SALT + pid).encode()).hexdigest()[:8], 16)
    return h < ASLC_GATE_FRACTION * 0x100000000


def base_gloss(g: str) -> str:
    return re.sub(r"\d+$", "", str(g).strip().upper())


def lexical_class(row: dict, lex: dict) -> str:
    """``lexical`` (a negative), ``lettershape`` (initialized or Name: report subset only), or ``excluded``."""
    b = base_gloss(row["Gloss"])
    if re.fullmatch(r"[A-Z]", b) or "#" in b or b.startswith("FS") or b in NUMBER_WORDS or re.search(r"\d", b):
        return "excluded"
    rec = lex.get(row.get("ASL-LEX Code"))
    if rec is None:
        return "excluded"
    if rec.get("FingerspelledLoanSign.2.0") == "1":
        return "excluded"
    if rec.get("Initialized.2.0") == "1" or rec.get("LexicalClass") == "Name":
        return "lettershape"
    return "lexical"


def no_name_or_number(text: str) -> bool:
    """English that is unlikely to contain fingerspelling: no digit, no capitalised word after the first word (except
    'I'), no all-caps token of 2+ letters, no title abbreviation."""
    if re.search(r"\d", text):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'\.-]*", text)
    for k, w in enumerate(words):
        core = w.strip(".'-")
        if len(core) >= 2 and core.isupper():
            return False
        if k > 0 and core[:1].isupper() and core not in ("I", "I'm", "I'll", "I've", "I'd"):
            return False
        if core.lower().rstrip(".") in TITLES:
            return False
    return True


def seeded_pick(items: list, n: int, per_key, cap: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    out, per = [], collections.Counter()
    for i in order:
        k = per_key(items[i])
        if per[k] >= cap:
            continue
        out.append(items[i])
        per[k] += 1
        if len(out) >= n:
            break
    return sorted(out, key=lambda r: json.dumps(r, sort_keys=True))


def select(aslc_rows: list[dict], lex: dict, h2s_rows: list[dict], components: dict) -> dict:
    by_class = collections.defaultdict(list)
    for r in aslc_rows:
        side = "gate" if gate_participant(r["Participant ID"]) else "train"
        by_class[(side, lexical_class(r, lex))].append(dict(file=r["Video file"], participant=r["Participant ID"],
                                                            gloss=r["Gloss"]))
    sets = dict(
        aslc_train=seeded_pick(by_class[("train", "lexical")], ASLC_TRAIN_N, lambda r: r["participant"],
                               ASLC_PER_SIGNER, SEED),
        aslc_gate=seeded_pick(by_class[("gate", "lexical")], ASLC_GATE_N, lambda r: r["participant"],
                              ASLC_PER_SIGNER_GATE, SEED + 1),
        aslc_gate_lettershape=seeded_pick(by_class[("gate", "lettershape")], ASLC_LETTERSHAPE_N,
                                          lambda r: r["participant"], ASLC_PER_SIGNER_GATE, SEED + 2))
    h2s = collections.defaultdict(list)
    for r in h2s_rows:
        c = components.get(r["SENTENCE_NAME"])
        if c in ("c02", "c04") and no_name_or_number(r["SENTENCE"]):
            h2s[c].append(dict(sentence=r["SENTENCE_NAME"], component=c))
    sets["h2s_train_c02"] = seeded_pick(h2s["c02"], H2S_TRAIN_N, lambda r: r["sentence"], 1, SEED + 3)
    sets["h2s_report_c04"] = sorted(h2s["c04"], key=lambda r: r["sentence"])
    parts = {side: sorted({r["Participant ID"] for r in aslc_rows if gate_participant(r["Participant ID"]) == (side == "gate")})
             for side in ("train", "gate")}
    counts = {k: len(v) for k, v in sets.items()}
    counts.update(aslc_train_participants=len({r["participant"] for r in sets["aslc_train"]}),
                  aslc_gate_participants=len({r["participant"] for r in sets["aslc_gate"]}),
                  participants_split=dict(train=len(parts["train"]), gate=len(parts["gate"])),
                  classes={f"{a}/{b}": len(v) for (a, b), v in sorted(by_class.items())},
                  h2s_candidates=dict(c02=len(h2s["c02"]), c04=len(h2s["c04"])))
    return dict(sets=sets, counts=counts, participants=parts)


def cmd_select(args) -> int:
    rows = []
    for sp in ("train", "val", "test"):
        p = Path(args.aslc_dir) / f"aslc_{sp}.csv"
        rows += list(csv.DictReader(io.StringIO(p.read_text())))
    lex = {r["Code"]: r for r in csv.DictReader(io.StringIO(Path(args.asllex).read_text(errors="ignore")))}
    h2s = list(csv.DictReader(io.StringIO(Path(args.how2sign_csv).read_text()), delimiter="\t"))
    components = json.loads(Path(args.fold_plan).read_text())["sample_components"]
    out = select(rows, lex, h2s, components)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name, items in out["sets"].items():
        b = json.dumps(items, indent=0, sort_keys=True).encode()
        (od / f"{name}.json").write_bytes(b)
        shas[name] = hashlib.sha256(b).hexdigest()
    (od / "participants.json").write_text(json.dumps(out["participants"], indent=0, sort_keys=True))
    summary = dict(counts=out["counts"], selection_sha256=shas,
                   inputs_sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in
                                  (("asllex", args.asllex), ("how2sign_csv", args.how2sign_csv),
                                   ("fold_plan", args.fold_plan))},
                   rules=dict(aslc_salt=ASLC_SALT, gate_fraction=ASLC_GATE_FRACTION, seed=SEED,
                              rest_frames=REST_FRAMES, number_words=sorted(NUMBER_WORDS)))
    (od / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps(summary["counts"], indent=1))
    return 0


# ---- build ---------------------------------------------------------------------------------------------------------------

STYLES = dict(aslc_train=("swap",), h2s_train_c02=("swap",), aslc_gate=("swap", "clean"),
              aslc_gate_lettershape=("swap", "clean"), h2s_report_c04=("swap", "clean"))


def r2():
    import boto3
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"],
                        aws_access_key_id=os.environ.get("R2_ACCESS_KEY_ID"),
                        aws_secret_access_key=os.environ.get("R2_SECRET_ACCESS_KEY")), os.environ["R2_BUCKET"]


def cut_rest(holistic: np.ndarray, times: np.ndarray, frames: int = REST_FRAMES):
    """The lead-in (first ``frames``) and return (last ``frames``) segments of a clip, or fewer when it is short."""
    n = len(holistic)
    k = min(frames, n // 2)
    if k < 2:
        return []
    return [("rest-start", holistic[:k], times[:k]), ("rest-end", holistic[n - k:], times[n - k:])]


def pack_negatives(paths, set_name: str, style: str, study: str, out_name: str) -> bytes:
    """A cache file of negatives (empty prompts): whole clips, plus rest segments for ASL Citizen sets."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fsboard as FSB
    clips = []
    for p, person in paths:
        z = np.load(p)
        h, t = z["holistic"].astype(np.float32), np.asarray(z["times"], dtype=np.float64)
        if len(t) < 2:
            continue
        w, hh = (int(v) for v in z["size"])
        fps = float(1 / np.median(np.diff(t)))
        parts = [("whole", h, t)]
        if study == "aslc":
            parts += cut_rest(h, t)
        for kind, hx, tx in parts:
            pose, left, right = FF.from_holistic_array(hx)
            clips.append(FSB.Clip(video_name=f"{Path(p).stem}:{kind}:{style}", signer_id=person, prompt="",
                                  fps=fps, width=w, height=hh, study=study, split="train", pose=pose, left=left,
                                  right=right, timestamps=np.round((tx - tx[0]) * 1e6).astype(np.int64)))
    return FSB.pack_clips(clips, out_name, f"{set_name}:{style}")


def cmd_build(args) -> int:
    import zipfile
    from signtranslator.data_engineering.remote_zip import r2_range_file
    from signtranslator.data_engineering import fsboard as FSB
    from fingerspelling_landmarks_v3 import extract
    s3, bucket = r2()
    sel = json.loads((Path(args.selection) / f"{args.set}.json").read_text())[: args.limit or None]
    aslc = args.set.startswith("aslc")
    z = zipfile.ZipFile(r2_range_file(s3, bucket, ASLC_ZIP if aslc else H2S_ZIP))
    names = set(z.namelist())
    work = Path(args.work_dir) / args.set
    (work / "videos").mkdir(parents=True, exist_ok=True)
    chunk = args.chunk
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    manifest = {}
    for c0 in range(0, len(sel), chunk):
        part = sel[c0:c0 + chunk]
        shard_names = {style: f"l1v3{args.set.replace('_', '')}-train.arrow-{c0 // chunk:05d}-of-{(len(sel) + chunk - 1) // chunk:05d}"
                       for style in STYLES[args.set]}
        if all(store.exists(f"{args.prefix}/{args.set}/{style}/{n}.npz") for style, n in shard_names.items()):
            continue
        vids, persons = [], []
        for item in part:
            member = (f"ASL_Citizen/videos/{item['file']}" if aslc
                      else next((m for m in (f"raw_videos/{item['sentence']}.mp4", f"{item['sentence']}.mp4") if m in names), None))
            if member is None or member not in names:
                member = next((m for m in names if m.endswith(f"/{item.get('file') or item.get('sentence') + '.mp4'}")), None)
            if member is None:
                continue
            dst = work / "videos" / Path(member).name
            if not dst.exists():
                dst.write_bytes(z.read(member))
            vids.append(dst)
            persons.append(item.get("participant") or item.get("component"))
        for style in STYLES[args.set]:
            out = extract(vids, work / f"holistic-{style}", workers=args.workers, rotation="auto", target_fps=30.,
                          swap_rb=(style == "swap"))
            payload = pack_negatives(list(zip(out, persons)), args.set, style, "aslc" if aslc else "h2s",
                                     shard_names[style])
            key = f"{args.prefix}/{args.set}/{style}/{shard_names[style]}.npz"
            if FSB.put_once(store, key, payload) == "exists_different":
                raise SystemExit(f"ALERT {key} differs")
            manifest[key] = hashlib.sha256(payload).hexdigest()
            for p in out:
                p.unlink()
        for v in vids:
            v.unlink()
        print(json.dumps(dict(set=args.set, done=min(c0 + chunk, len(sel)), of=len(sel))), flush=True)
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("select")
    c.add_argument("--aslc-dir", required=True)
    c.add_argument("--asllex", required=True)
    c.add_argument("--how2sign-csv", required=True)
    c.add_argument("--fold-plan", required=True)
    c.add_argument("--out-dir", required=True)
    c.set_defaults(func=cmd_select)
    c = sub.add_parser("build")
    c.add_argument("--selection", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--set", required=True, choices=sorted(STYLES))
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--chunk", type=int, default=200)
    c.add_argument("--limit", type=int)
    c.add_argument("--prefix", default=PREFIX, help="R2 prefix (a scratch prefix for smoke runs)")
    c.set_defaults(func=cmd_build)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
