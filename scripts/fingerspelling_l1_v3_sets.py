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
              aslc_gate_lettershape=("swap", "clean"), h2s_report_c04=("swap", "clean"),
              aslc_train_check=("clean",))
#: A data-only check set: 400 TRAIN-SIDE ASL Citizen clips (a seeded subset of aslc_train) extracted clean, so the
#: style statistics and the GF-rest definition can be redone on train-side signers (paired with their swapped
#: aslc_train extraction). Never trained on, never a gate. Selection: :func:`check_selection`.
CHECK_N, CHECK_SEED = 400, SEED + 5
#: Negative-dev: the NEGDEV_N train-side ASL Citizen participants with the lowest SHA-256(NEGDEV_SALT + participant);
#: their items leave training and select the checkpoint (pinned in the pins file; the shards are unchanged).
NEGDEV_SALT, NEGDEV_N = "l1v3-negdev-v2:", 6
PINS_VERSION = "l1v3-sets-pins-v1"


def check_selection(train_items: list[dict], n: int = CHECK_N, seed: int = CHECK_SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(train_items), size=min(n, len(train_items)), replace=False).tolist())
    return [train_items[i] for i in pick]


def negdev_participants(train_items: list[dict], n: int = NEGDEV_N, salt: str = NEGDEV_SALT) -> list[str]:
    """Person keys (``aslc:<participant>``, as the corpus names them) of the negative-dev participants."""
    people = sorted({r["participant"] for r in train_items})
    ranked = sorted(people, key=lambda p: hashlib.sha256((salt + p).encode()).hexdigest())
    return sorted(f"aslc:{p}" for p in ranked[:n])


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


def cmd_select_check(args) -> int:
    """Write aslc_train_check.json (the rule's 400-clip train-side subset) next to the selection, and to R2 once."""
    from signtranslator.data_engineering import fsboard as FSB
    from signtranslator.data.text_motion_dataset import R2Store
    d = Path(args.selection)
    items = check_selection(json.loads((d / "aslc_train.json").read_text()))
    b = json.dumps(items, indent=0, sort_keys=True).encode()
    (d / "aslc_train_check.json").write_bytes(b)
    print(FSB.put_once(R2Store(os.environ), f"{args.prefix}/selection/aslc_train_check.json", b),
          hashlib.sha256(b).hexdigest(), len(items))
    return 0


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


# ---- GX (isolated citation letters) and 2M-Flores (report) ----------------------------------------------------------------

GX_SELECTION = ROOT / "reports" / "fingerspelling_l1_v3_gx_selection.json"
ASLLVD_ZIPS = "acquisition/2026-10-17-v1/asllrp-dai2-v1/asllvd-citation/"
FLORES2M = "acquisition/2026-10-30-v1/2m-flores-asl/"
#: 2M-Flores fingerspelled words: hyphenated single letters in the gloss line (V-A-L-V-E).
FS_GLOSS = re.compile(r"(?<![A-Za-z-])([A-Za-z](?:-[A-Za-z]){1,})(?![A-Za-z-])")


def gx_records(asllvd: dict, wlasl: dict) -> list[dict]:
    """The committed GX selection (reports/fingerspelling_l1_v3_gx_selection.md), from the two manifests."""
    out = []
    for r in asllvd["records"]:
        lab = str(r["gloss"].get("label") or "")
        if re.fullmatch(r"[A-Z]", lab) and r["source"].get("camera") == 1:
            out.append(dict(study="asllvd", sign=r["sign"], letter=lab.lower(), signer=str(r["performer_sha256"])[:12]))
    for r in wlasl["records"]:
        lab = str(r["gloss"].get("label") or "")
        if re.fullmatch(r"[a-z]", lab):
            out.append(dict(study="wlasl", sign=r["sign"], letter=lab, signer=str(r["performer_sha256"])[:12],
                            zip_key=r["source"]["zip_key"], member=r["source"]["member"]))
    return sorted(out, key=lambda r: (r["study"], r["sign"]))


def flores2m_select(manifest: dict, seed: int = SEED + 4) -> list[dict]:
    """Every 2M-Flores sentence with a spelled word, and as many without (seeded): metadata only."""
    fs, neg = [], []
    for r in manifest["records"]:
        terms = [t.replace("-", "").lower() for t in FS_GLOSS.findall(r["source"].get("gloss") or "")]
        base = r["sign"].split(":", 1)[1]
        doc = hashlib.sha256(str(r["source"].get("URL")).encode()).hexdigest()[:12]
        (fs if terms else neg).append(dict(base=base, terms=terms, document=doc, seconds=r["continuous"]["seconds"]))
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(neg), size=min(len(fs), len(neg)), replace=False).tolist())
    return sorted(fs + [neg[i] for i in pick], key=lambda r: r["base"])


def flores2m_paths(index: dict, rows: list[dict]) -> dict:
    """base -> the dataset path of its video (the files carry .MOV, .mov or .mp4); refuses a missing or doubled one."""
    by = {}
    for f in index["files"]:
        path = f["path"]
        if path.startswith("data/") and Path(path).suffix.lower() in (".mov", ".mp4"):
            by.setdefault(str(Path(path).with_suffix(""))[len("data/"):], []).append(path)
    out = {}
    for r in rows:
        got = by.get(r["base"], [])
        if len(got) != 1:
            raise SystemExit(f"ALERT 2M-Flores {r['base']}: {len(got)} videos")
        out[r["base"]] = got[0]
    return out


def pack_extracted(rows: list[dict], paths, study_of, prompt_of, name_of, signer_of, out_name: str, tag: str) -> bytes:
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fsboard as FSB
    clips = []
    for r, p in zip(rows, paths):
        z = np.load(p)
        h, t = z["holistic"].astype(np.float32), np.asarray(z["times"], dtype=np.float64)
        if len(t) < 2:
            raise SystemExit(f"ALERT {p}: fewer than 2 frames")
        w, hh = (int(v) for v in z["size"])
        pose, left, right = FF.from_holistic_array(h)
        clips.append(FSB.Clip(video_name=name_of(r), signer_id=signer_of(r), prompt=prompt_of(r),
                              fps=float(1 / np.median(np.diff(t))), width=w, height=hh, study=study_of(r), split="gate",
                              pose=pose, left=left, right=right, timestamps=np.round((t - t[0]) * 1e6).astype(np.int64)))
    return FSB.pack_clips(clips, out_name, tag)


def cmd_build_gx(args) -> int:
    import zipfile
    from signtranslator.data_engineering.remote_zip import r2_range_file
    from signtranslator.data_engineering import fsboard as FSB
    from fingerspelling_landmarks_v3 import extract
    from signtranslator.data.text_motion_dataset import R2Store
    sel = json.loads(GX_SELECTION.read_text())
    man = {k: json.loads(Path(getattr(args, k)).read_text()) for k in ("asllvd", "wlasl")}
    for k in man:
        if hashlib.sha256(Path(getattr(args, k)).read_bytes()).hexdigest() != sel["manifests_sha256"][k]:
            raise SystemExit(f"ALERT the {k} manifest is not the one the selection was made from")
    rows = gx_records(man["asllvd"], man["wlasl"])
    if len(rows) != sel["counts"]["total"]:
        raise SystemExit("ALERT GX rows differ from the committed count")
    s3, bucket = r2()
    members = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=ASLLVD_ZIPS):
        for o in page.get("Contents", []):
            if o["Key"].endswith(".zip"):
                for m in zipfile.ZipFile(r2_range_file(s3, bucket, o["Key"])).namelist():
                    members[Path(m).stem] = (o["Key"], m)
    work = Path(args.work_dir) / "gx"
    (work / "videos").mkdir(parents=True, exist_ok=True)
    vids = []
    zips = {}
    for r in rows:
        zk, m = members[r["sign"]] if r["study"] == "asllvd" else (r["zip_key"], r["member"])
        z = zips.setdefault(zk, zipfile.ZipFile(r2_range_file(s3, bucket, zk)))
        dst = work / "videos" / f"{r['study']}-{Path(m).name}"
        if not dst.exists():
            dst.write_bytes(z.read(m))
        vids.append(dst)
    names = [f"{r['study']}-{Path(v).stem}" for r, v in zip(rows, vids)]
    out = extract(vids, work / "holistic", names=names, workers=args.workers, rotation="auto", target_fps=30.)
    name = "l1v3gx-gate.arrow-00000-of-00001"
    payload = pack_extracted(rows, out, lambda r: r["study"], lambda r: r["letter"], lambda r: r["sign"],
                             lambda r: r["signer"], name, hashlib.sha256(GX_SELECTION.read_bytes()).hexdigest())
    key = f"{args.prefix}/gx/{name}.npz"
    if FSB.put_once(R2Store(os.environ), key, payload) == "exists_different":
        raise SystemExit(f"ALERT {key} differs")
    print(json.dumps(dict(key=key, sha256=hashlib.sha256(payload).hexdigest(), clips=len(rows))))
    for p in list(out) + vids:
        p.unlink()
    return 0


def cmd_build_flores2m(args) -> int:
    from signtranslator.data_engineering import fsboard as FSB
    from fingerspelling_landmarks_v3 import extract
    from signtranslator.data.text_motion_dataset import R2Store
    manifest = json.loads(Path(args.manifest).read_text())
    rows = flores2m_select(manifest)
    s3, bucket = r2()
    index = json.loads(s3.get_object(Bucket=bucket, Key=f"{FLORES2M}INDEX.json")["Body"].read())
    path_of = flores2m_paths(index, rows)
    work = Path(args.work_dir) / "flores2m"
    (work / "videos").mkdir(parents=True, exist_ok=True)
    out = []
    for c0 in range(0, len(rows), args.chunk):
        part = rows[c0:c0 + args.chunk]
        vids = []
        for r in part:
            path = path_of[r["base"]]
            dst = work / "videos" / (r["base"].replace("/", "_") + Path(path).suffix)
            if not dst.exists():
                s3.download_file(bucket, f"{FLORES2M}files/{path}", str(dst))
            vids.append(dst)
        got = extract(vids, work / "holistic", workers=args.workers, rotation="auto", target_fps=30.)
        out += got
        for v in vids:
            v.unlink()
        print(json.dumps(dict(done=min(c0 + args.chunk, len(rows)), of=len(rows))), flush=True)
    name = "l1v3flores2m-gate.arrow-00000-of-00001"
    payload = pack_extracted(rows, out, lambda r: "flores2m", lambda r: "\t".join(r["terms"]),
                             lambda r: f"{r['document']}|{r['base']}", lambda r: "2mflores", name,
                             hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest())
    key = f"{args.prefix}/flores2m/{name}.npz"
    if FSB.put_once(R2Store(os.environ), key, payload) == "exists_different":
        raise SystemExit(f"ALERT {key} differs")
    print(json.dumps(dict(key=key, sha256=hashlib.sha256(payload).hexdigest(), sentences=len(rows),
                          with_fs=sum(1 for r in rows if r["terms"]), words=sum(len(r["terms"]) for r in rows))))
    for p in out:
        p.unlink()
    return 0


def cmd_pin(args) -> int:
    """Write the pins file (reports/fingerspelling_l1_v3_sets.json): every shard of every built set (key, SHA-256 of
    the bytes as stored), each set's item count, GX and 2M-Flores, and the selection lists' SHA-256. Refuses a set
    whose shards are incomplete (a missing ``-of-`` index) or whose item count differs from the selection."""
    from signtranslator.data_engineering import fsboard as FSB
    s3, bucket = r2()
    sel = json.loads((Path(args.selection) / "summary.json").read_text())
    train_items = json.loads((Path(args.selection) / "aslc_train.json").read_text())
    check_bytes = (Path(args.selection) / "aslc_train_check.json").read_bytes()
    if json.loads(check_bytes) != check_selection(train_items):
        raise SystemExit("ALERT aslc_train_check.json is not the rule's subset of aslc_train")
    sel["counts"]["aslc_train_check"] = len(json.loads(check_bytes))
    out = dict(version=PINS_VERSION, prefix=args.prefix, selection_sha256=dict(
        sel["selection_sha256"], aslc_train_check=hashlib.sha256(check_bytes).hexdigest()), sets={}, clips={},
        negdev=dict(salt=NEGDEV_SALT, n=NEGDEV_N, participants=negdev_participants(train_items)))
    for name, styles in sorted(STYLES.items()):
        for style in styles:
            keys = []
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{args.prefix}/{name}/{style}/"):
                keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".npz")]
            keys.sort()
            if not keys:
                raise SystemExit(f"ALERT {name}/{style}: no shards")
            total = int(re.search(r"-of-(\d+)", keys[0]).group(1))
            if len(keys) != total:
                raise SystemExit(f"ALERT {name}/{style}: {len(keys)} of {total} shards")
            shards, clips, videos = [], 0, set()
            for k in keys:
                b = s3.get_object(Bucket=bucket, Key=k)["Body"].read()
                shards.append(dict(key=k, sha256=hashlib.sha256(b).hexdigest()))
                recs = FSB.read_index(b)["clips"]
                clips += len(recs)
                videos |= {r["video_name"].split(":")[0] for r in recs}
            want = sel["counts"][name]
            if len(videos) != want:
                print(json.dumps(dict(warning=f"{name}/{style}: {len(videos)} videos of {want} selected")))
            out["sets"][f"{name}/{style}"] = shards
            out["clips"][f"{name}/{style}"] = clips
            out.setdefault("videos", {})[f"{name}/{style}"] = len(videos)
    for tag in ("gx", "flores2m"):
        keys = [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=f"{args.prefix}/{tag}/").get("Contents", [])
                if o["Key"].endswith(".npz")]
        if len(keys) == 1:
            b = s3.get_object(Bucket=bucket, Key=keys[0])["Body"].read()
            out[tag] = dict(key=keys[0], sha256=hashlib.sha256(b).hexdigest(), clips=len(FSB.read_index(b)["clips"]))
        elif tag == "gx":
            raise SystemExit("ALERT GX is not built")
    text = (json.dumps(out, indent=1, sort_keys=True) + "\n").encode()
    from signtranslator.data.text_motion_dataset import R2Store
    key = f"{args.prefix}/pins/{PINS_VERSION}.json"                 # write-once, versioned
    if FSB.put_once(R2Store(os.environ), key, text) == "exists_different":
        raise SystemExit(f"ALERT {key} exists with other pins: bump PINS_VERSION, never overwrite")
    Path(args.out).write_bytes(text)
    print(json.dumps(dict(out["clips"], gx=out["gx"]["clips"], flores2m=(out.get("flores2m") or {}).get("clips"))))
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
    c = sub.add_parser("build-gx")
    c.add_argument("--asllvd", required=True)
    c.add_argument("--wlasl", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--prefix", default=PREFIX)
    c.set_defaults(func=cmd_build_gx)
    c = sub.add_parser("build-flores2m")
    c.add_argument("--manifest", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--workers", type=int, default=2)
    c.add_argument("--chunk", type=int, default=8)
    c.add_argument("--prefix", default=PREFIX)
    c.set_defaults(func=cmd_build_flores2m)
    c = sub.add_parser("select-check")
    c.add_argument("--selection", required=True)
    c.add_argument("--prefix", default=PREFIX)
    c.set_defaults(func=cmd_select_check)
    c = sub.add_parser("pin")
    c.add_argument("--selection", required=True)
    c.add_argument("--out", default=str(ROOT / "reports" / "fingerspelling_l1_v3_sets.json"))
    c.add_argument("--prefix", default=PREFIX)
    c.set_defaults(func=cmd_pin)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
