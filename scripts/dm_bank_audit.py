"""News word bank: the fluent-signer audit package (precondition of the candidate v7 read). Reads no reader output.

For each audited word (the bank words candidate v7 fills on the development text, ``reports/dm_bank_dev_coverage.json``'s ``top``), one
side-by-side clip: the word's **medoid exemplar** (the index entry's draw-0 instance) rendered on RC0's avatar (``render_avatar.py``,
avatar code digest ``5ea19db3…``, Blender 5.3.0, 768 px, RC0's finger filter E applied as candidate v7 composes it), beside the **source
span of the real recording** (the same seconds, cut from the stored raw episode video, or the stored clip for the few clip-fallback
items). Then the recording again with one second of context each side and the span framed in yellow.

**Sources and guards.** Every DailyMoth read goes through ``dm_bank_source.BankStore`` (the filtered prefix through ``GuardedFetch``, the
bank's own prefix through ``guard_derived_key``). The medoid is proved to be the index's draw-0 exemplar: the exemplar state's timestamps
equal the S1 state's 24 fps timestamps over the exemplar window of ``rank_instances(gate)[0]``. Raw videos are checked against the S1
plan's SHA-256, downloaded one episode at a time and deleted after use.

**Storage.** Everything a render makes (the avatar render's folder, the filtered exemplar state, the cuts, the side-by-side) goes to R2
under ``RENDER_PREFIX/<code>/`` with an ``INDEX.json`` (bytes and SHA-256 of every file, the source keys and SHA-256s) and a top-level
``INDEX.json``. Locally only the package zip is kept. Item names, episode dates and source seconds stay in R2 (private), never in the
repository.

**Codes.** W001… in keyed-hash order of the lemma (``AUDIT_SALT``), so the order says nothing about frequency.

**Names.** A bank word written with a capital in at least half of its mid-caption uses in the training-safe captions is a name or an
acronym (``name_lemmas``; 172 of the 533). It is flagged on the sheet, and the read's pinned index keeps a name only when the audit says
yes (``audited_index``). (The first version flagged words outside the content-word lexicon, which marked "lockdown" a name; replaced
before any auditor saw a sheet.)

    python scripts/dm_bank_audit.py select --cache-dir C
    python scripts/dm_bank_audit.py names --cache-dir C
    python scripts/dm_bank_audit.py render --cache-dir C --work-dir W
    python scripts/dm_bank_audit.py package --cache-dir C --work-dir W --out-zip Z
    python scripts/dm_bank_audit.py apply --cache-dir C --answers A1.csv [A2.csv ...]       after the audit: the read's index
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

RENDER_PREFIX = "renders/dm-bank-audit-2026-12-31"
AUDIT_SALT = "dm-bank-audit-v1|"
INDEX_SHA256 = "8e8a7c0f6dbe5abbfba0028ceeee7febf903a08d49b7c2b79f2dcd8d3bf72a63"
GATE_SHA256 = "d6b0d24023ae98ab4a7ff7bb85678987dab0f1c4310bc1a96e200a00445d82aa"
PLAN_SHA256 = "4461ad00ab2d6582161122dbecdd72b63fedb1b3f949c6ad561b50025accca4d"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
HEIGHT = 540
FPS = 24
CONTEXT_SECONDS = 1.0
SLOW = (1.0, 0.5, 0.5)          # the side-by-side plays at these speeds, one after another
TEMPLATE_DIR = ROOT / "reviewer_package" / "bank_audit"
#: what the English word means in the captions where candidate v7 fills it (homographs only; FILL_HOMOGRAPHS)
SENSE = {"bank": "a bank (money)", "bond": "bail bond (money)", "check": "a check / to check", "content": "content (what is in it)",
         "degree": "degree, as in second-degree murder", "guard": "a security guard", "lie": "to lie down (lying face down)",
         "march": "to march / the month (either)", "mean": "to mean (this means that)", "rule": "a rule / to rule", "sentence": "a prison sentence",
         "state": "a state (Florida) / to state", "toll": "death toll", "try": "to try (attempt)"}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_order(lemmas) -> list[str]:
    return sorted(lemmas, key=lambda w: (sha256((AUDIT_SALT + w).encode()), w))


NAME_SHARE = .5
LEMMAS_SHA256 = "3c8075997c316d86bfe2d61f238447ff7a6fa63453312bbacbe52a286f5d3fad"


def name_lemmas(captions, words, surface: dict) -> tuple[set, dict]:
    """(names, counts): the bank words written with a capital in at least ``NAME_SHARE`` of their uses past a caption's first word, in
    the training-safe captions (a surface form counts for its lemma: ``surface``, the lemma plan's)."""
    import re
    words = set(words)
    n, up = {}, {}
    for c in captions:
        for t in re.findall(r"[A-Za-z][A-Za-z'.-]*", c)[1:]:
            low = t.lower().strip(".'")
            lem = surface.get(low) if surface.get(low) in words else (low if low in words else None)
            if lem is None:
                continue
            n[lem] = n.get(lem, 0) + 1
            up[lem] = up.get(lem, 0) + t[0].isupper()
    names = {w for w in words if n.get(w) and up[w] / n[w] >= NAME_SHARE}
    return names, {w: [up.get(w, 0), n.get(w, 0)] for w in sorted(words)}


def is_name(lemma: str, names) -> bool:
    return lemma in names


# ---- select --------------------------------------------------------------------------------------------------------------------------

def load_inputs(cache: Path) -> dict:
    """The pinned index and gate (cached by the coverage report's fetch) and the coverage report's audit list."""
    raw = (cache / "index.json").read_bytes()
    if sha256(raw) != INDEX_SHA256:
        raise SystemExit("index.json: not the pinned bank index")
    graw = (cache / "gate.json").read_bytes()
    if sha256(graw) != GATE_SHA256:
        raise SystemExit("gate.json: not the pinned gate")
    cov = json.loads((ROOT / "reports" / "dm_bank_dev_coverage.json").read_text())
    if cov.get("index_sha256") != INDEX_SHA256:
        raise SystemExit("the coverage report is not on the pinned index")
    return dict(index=json.loads(raw), gate=json.loads(graw)["words"], top=[t["lemma"] for t in cov["bank_words"]["top"]])


def audit_list(inputs: dict, names=frozenset()) -> list[dict]:
    """[{code, lemma, entry, flags}] in code order: every bank word candidate v7 fills on the development text."""
    from signtranslator.generation import dm_bank as B
    words = inputs["top"]
    if len(set(words)) != len(words) or any(B.entry_of(w) not in inputs["index"]["entries"] for w in words):
        raise SystemExit("the audit list names a word twice or a word without a bank entry")
    out = []
    for k, w in enumerate(code_order(words), 1):
        flags = (["homograph"] if w in B.FILL_HOMOGRAPHS else []) + (["name"] if is_name(w, names) else [])
        out.append(dict(code=f"W{k:03d}", lemma=w, entry=B.entry_of(w), flags=flags, sense=SENSE.get(w, "")))
    return out


def same_state(a, b) -> bool:
    """Two states with the same clock and the same values, validity and observation flags on every channel (the exemplar rebuilt from
    its S1 source against the stored one; ``take_frames`` restarts the clock at the source's first frame, so values decide)."""
    if set(a.channels) != set(b.channels) or not np.allclose(np.asarray(a.timestamps), np.asarray(b.timestamps), atol=1e-9):
        return False
    return all(np.array_equal(a.channels[n].values, b.channels[n].values, equal_nan=True) and np.array_equal(a.channels[n].valid, b.channels[n].valid)
               and np.array_equal(a.channels[n].observed, b.channels[n].observed) for n in a.channels)


def medoid_source(store, gate_word: dict, entry: dict) -> dict:
    """The medoid exemplar's source: the S1 item, its report, and the exemplar window's seconds in the source video, proved equal to
    the index entry's draw-0 exemplar (timestamps)."""
    import dm_bank_build as BB
    from signtranslator.data import dm_bank_source as S
    from signtranslator.generation import dm_bank as B
    from signtranslator.generation.compositional import take_frames
    from signtranslator.pose.multichannel import MultichannelMotion
    m = BB.rank_instances(gate_word)[0]
    rep = json.loads(store.get(S.derived_key("s1", "reports", m["item"], ".json")))
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "s.npz").write_bytes(store.get(rep["state_key"]))
        s24 = B.at_rate(MultichannelMotion.load(Path(t) / "s.npz", expected_sha256=rep["state_sha256"]))
        (Path(t) / "e.npz").write_bytes(store.get(entry["state_key"]))
        ex = MultichannelMotion.load(Path(t) / "e.npz", expected_sha256=entry["state_sha256"])
    ts = np.asarray(s24.timestamps, float)
    first, last = B.exemplar_window(m["lo"], m["hi"], len(ts))
    if not same_state(take_frames(s24, np.arange(first, last + 1)), ex):
        raise SystemExit(f"{entry['entry']}: the medoid instance is not the index's draw-0 exemplar")
    return dict(item=m["item"], kind=rep["kind"], clip=rep["clip"], episode=m["episode"], state_key=rep["state_key"],
                start=float(ts[first]), stop=float(ts[last] + 1. / FPS), core=[float(ts[m["lo"]]), float(ts[m["hi"]] + 1. / FPS)],
                frames=int(last - first + 1))


def select_main(a) -> int:
    from signtranslator.data import dm_bank_source as S
    cache = Path(a.cache_dir)
    inputs = load_inputs(cache)
    store = S.BankStore(S.make_store(a.store))
    plan_raw = store.get(f"{S.BANK_PREFIX}/s1/plan.json")
    if sha256(plan_raw) != PLAN_SHA256:
        raise SystemExit("the S1 plan is not the pinned one")
    plan = json.loads(plan_raw)
    rows = []
    for r in audit_list(inputs):
        src = medoid_source(store, inputs["gate"][r["lemma"]], inputs["index"]["entries"][r["entry"]])
        if src["kind"] == "raw":
            rv = plan["raw_videos"][src["episode"]]
            src.update(video_key=rv["key"], video_sha256=rv["sha256"], video_bytes=rv["bytes"])
        else:
            item = next(i for i in plan["items"][src["episode"]] if i["item"] == src["item"])
            src.update(video_key=item["key"], video_sha256=item["sha256"], video_bytes=None)
        rows.append(dict(r, source=src))
    (cache / "audit_selection.json").write_text(json.dumps(dict(index_sha256=INDEX_SHA256, words=rows), indent=1))   # private: never committed
    names = sum("name" in r["flags"] for r in rows)
    homs = sum("homograph" in r["flags"] for r in rows)
    print(json.dumps(dict(words=len(rows), names=names, homographs=homs, episodes=len({r["source"]["episode"] for r in rows}),
                          raw=sum(r["source"]["kind"] == "raw" for r in rows))))
    return 0


def names_main(a) -> int:
    """The names (``name_lemmas``) of all 533 bank words, from the training-safe captions through the guarded store; the selection's
    flags set from them; ``names.json`` stored beside the renders (bank words and counts only)."""
    from signtranslator.data import dm_bank_source as S
    cache = Path(a.cache_dir)
    inputs = load_inputs(cache)
    lraw = (cache / "lemmas.json").read_bytes()
    if sha256(lraw) != LEMMAS_SHA256:
        raise SystemExit("lemmas.json: not the pinned lemma plan")
    raw = S.make_store(a.store)
    store = S.BankStore(raw)
    captions = [line.split("\t")[-1] for line in store.get(S.TRAIN_TSV).decode("utf-8").splitlines()[1:] if line.strip()]
    words = sorted({e["lemma"] for e in inputs["index"]["entries"].values()})
    names, counts = name_lemmas(captions, words, json.loads(lraw)["surface"])
    sel_path = cache / "audit_selection.json"
    sel = json.loads(sel_path.read_text())
    for r in sel["words"]:
        r["flags"] = [f for f in r["flags"] if f != "name"] + (["name"] if r["lemma"] in names else [])
    sel_path.write_text(json.dumps(sel, indent=1))
    body = json.dumps(dict(rule=f"capital in >= {NAME_SHARE} of mid-caption uses, training-safe captions", index_sha256=INDEX_SHA256,
                           names=sorted(names), counts=counts), indent=1, sort_keys=True).encode()
    RenderStore(raw).put(f"{RENDER_PREFIX}/names.json", body)
    print(json.dumps(dict(names=len(names), audited_names=sum("name" in r["flags"] for r in sel["words"]), sha256=sha256(body))))
    return 0


# ---- render ----------------------------------------------------------------------------------------------------------------------

class RenderStore:
    """Write-once puts under ``RENDER_PREFIX`` only (the renders rule: everything to R2, re-read and verified by ``R2Store.put``)."""

    def __init__(self, raw) -> None:
        self._s = raw

    def put(self, key: str, payload: bytes) -> str:
        if not key.startswith(RENDER_PREFIX + "/") or ".." in key:
            raise PermissionError(f"{key}: the audit writes under {RENDER_PREFIX}/ only")
        if self._s.exists(key):
            if sha256(self._s.get(key)) != sha256(payload):
                raise PermissionError(f"{key}: already stored with other bytes (write-once)")
            return sha256(payload)
        return self._s.put(key, payload)

    def exists(self, key: str) -> bool:
        return self._s.exists(key)

    def get(self, key: str) -> bytes:
        if not key.startswith(RENDER_PREFIX + "/"):
            raise PermissionError(f"{key}: outside the audit's prefix")
        return self._s.get(key)


def ffmpeg(*args) -> None:
    done = subprocess.run(["nice", "-n", "10", "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {done.stderr[-2000:]}")


def header_png(path: Path, code: str, width: int) -> None:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (width, 56), (24, 24, 24))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    d.text((16, 12), code, fill=(255, 255, 255), font=font)
    d.text((HEIGHT // 2 - 40, 12), "AVATAR", fill=(200, 200, 200), font=font)
    d.text((HEIGHT + (width - HEIGHT) // 2 - 80, 12), "RECORDING", fill=(200, 200, 200), font=font)
    img.save(path)


def side_by_side(avatar: Path, video: Path, src: dict, code: str, work: Path) -> dict:
    """The clip: [avatar | recording] at each ``SLOW`` speed, then the recording with context and the span framed. Returns the files."""
    real = work / "real_span.mp4"
    ctx = work / "real_context.mp4"
    out = work / f"{code}.mp4"
    head = work / "header.png"
    w_real = int(round(HEIGHT * 16 / 9 / 2) * 2)
    width = HEIGHT + w_real
    header_png(head, code, width)
    ffmpeg("-ss", f"{src['start']:.4f}", "-i", video, "-t", f"{src['stop'] - src['start']:.4f}", "-an",
           "-vf", f"fps={FPS},scale={w_real}:{HEIGHT}:force_original_aspect_ratio=decrease,pad={w_real}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", real)
    c0 = max(0., src["start"] - CONTEXT_SECONDS)
    a, b = src["start"] - c0, src["stop"] - c0
    ffmpeg("-ss", f"{c0:.4f}", "-i", video, "-t", f"{src['stop'] + CONTEXT_SECONDS - c0:.4f}", "-an",
           "-vf", f"fps={FPS},scale={w_real}:{HEIGHT}:force_original_aspect_ratio=decrease,pad={w_real}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,"
                  f"drawbox=x=0:y=0:w=iw:h=ih:color=yellow:t=12:enable='between(t,{a:.3f},{b:.3f})',pad={width}:{HEIGHT}:{HEIGHT}:0",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", ctx)
    parts, filt = [], []
    for k, speed in enumerate(SLOW):
        filt.append(f"[0:v]fps={FPS},scale={HEIGHT}:{HEIGHT},setpts=PTS/{speed}[a{k}];[1:v]setpts=PTS/{speed}[r{k}];"
                    f"[a{k}][r{k}]hstack=inputs=2:shortest=1,fps={FPS},tpad=stop_mode=clone:stop_duration=0.4[s{k}]")
        parts.append(f"[s{k}]")
    filt.append(f"[2:v]fps={FPS},setsar=1[c]")
    filt.append("".join(parts) + f"[c]concat=n={len(SLOW) + 1}:v=1:a=0[body];[3:v]scale={width}:56[h];[h][body]vstack=inputs=2:shortest=1[out]")
    ffmpeg("-i", avatar, "-i", real, "-i", ctx, "-loop", "1", "-framerate", FPS, "-i", head, "-filter_complex", ";".join(filt),
           "-map", "[out]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out)
    return dict(real=real, context=ctx, clip=out, header=head)


def render_one(row: dict, store, rstore, video: Path, work: Path, cfg: dict) -> dict:
    """Render, cut, compose and store one word; returns its INDEX record."""
    import rc_translate as rc
    from signtranslator.generation.composition_v2 import finger_filter_state
    from signtranslator.pose.multichannel import MultichannelMotion
    code, entry = row["code"], row["entry_record"]
    prefix = f"{RENDER_PREFIX}/{code}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "exemplar.npz").write_bytes(store.get(entry["state_key"]))
    st = MultichannelMotion.load(work / "exemplar.npz", expected_sha256=entry["state_sha256"])
    f = cfg["finger_filter"]
    filtered = finger_filter_state(st, f["hz"], order=f["order"])
    fsha = filtered.save(work / "exemplar_filtered.npz")
    v = rc.render(work / "exemplar_filtered.npz", fsha, work / "render", resolution=cfg["avatar"]["resolution"], blender=BLENDER)
    if not v["acceptance"]["passed"]:
        print(f"{code}: the render's acceptance check did not pass (kept and recorded)", flush=True)
    files = side_by_side(work / "render" / "avatar.mp4", video, row["source"], code, work)
    stored = {}
    for path in sorted(p for p in work.rglob("*") if p.is_file()):
        rel = path.relative_to(work).as_posix()
        stored[rel] = dict(bytes=path.stat().st_size, sha256=rstore.put(f"{prefix}/{rel}", path.read_bytes()))
    rec = dict(code=code, lemma=row["lemma"], flags=row["flags"], exemplar=dict(key=entry["state_key"], sha256=entry["state_sha256"]),
               filtered_state_sha256=fsha, finger_filter=dict(hz=f["hz"], order=f["order"]), source=row["source"],
               render=rc.render_summary(v), files=stored, clip_sha256=stored[f"{code}.mp4"]["sha256"])
    rstore.put(f"{prefix}/INDEX.json", json.dumps(rec, indent=1, sort_keys=True).encode())
    return rec


def render_main(a) -> int:
    import rc_translate as rc
    from signtranslator.data import dm_bank_source as S
    cache, work = Path(a.cache_dir), Path(a.work_dir)
    sel = json.loads((cache / "audit_selection.json").read_text())
    if sel["index_sha256"] != INDEX_SHA256:
        raise SystemExit("the selection is not on the pinned index")
    index = load_inputs(cache)["index"]
    cfg = json.loads(rc.CANDIDATE_V6.read_text())
    rc.check_avatar(cfg, BLENDER)                          # RC0's avatar: code digest 5ea19db3, Blender 5.3.0, settings core
    raw = S.make_store(a.store)
    store, rstore = S.BankStore(raw), RenderStore(raw)
    clips = work / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    records = {}
    by_video: dict[str, list] = {}
    for r in sel["words"]:
        if not a.only or r["code"] in a.only:
            by_video.setdefault(r["source"]["video_key"], []).append(r)
    for vkey, rows in sorted(by_video.items()):
        todo = [r for r in rows if not rstore.exists(f"{RENDER_PREFIX}/{r['code']}/INDEX.json")]
        for r in rows:
            if r not in todo:
                rec = json.loads(rstore.get(f"{RENDER_PREFIX}/{r['code']}/INDEX.json"))
                records[r["code"]] = rec
                if not (clips / f"{r['code']}.mp4").exists():
                    data = rstore.get(f"{RENDER_PREFIX}/{r['code']}/{r['code']}.mp4")
                    if sha256(data) != rec["clip_sha256"]:
                        raise SystemExit(f"{r['code']}: stored clip differs from its INDEX")
                    (clips / f"{r['code']}.mp4").write_bytes(data)
        if not todo:
            continue
        with tempfile.TemporaryDirectory(dir=work) as t:
            video = Path(t) / "source.mp4"
            payload = store.get(vkey)
            if sha256(payload) != rows[0]["source"]["video_sha256"]:
                raise SystemExit("a source video differs from the S1 plan")
            video.write_bytes(payload)
            del payload
            for r in todo:
                rec = render_one(dict(r, entry_record=index["entries"][r["entry"]]), store, rstore, video, Path(t) / r["code"], cfg)
                shutil.copy(Path(t) / r["code"] / f"{r['code']}.mp4", clips / f"{r['code']}.mp4")
                records[r["code"]] = rec
                print(f"{r['code']} done ({len(records)}/{len(sel['words'])})", flush=True)
    if a.only:
        print(json.dumps(dict(trial=sorted(records))))
        return 0
    top = dict(kind="dm-bank-audit-renders", index_sha256=INDEX_SHA256, avatar=cfg["avatar"], words=len(records),
               clips={c: dict(lemma=x["lemma"], index=f"{RENDER_PREFIX}/{c}/INDEX.json", clip_sha256=x["clip_sha256"],
                              acceptance=x["render"]["acceptance"]) for c, x in sorted(records.items())})
    body = json.dumps(top, indent=1, sort_keys=True).encode()
    if rstore.exists(f"{RENDER_PREFIX}/INDEX.json") and sha256(rstore.get(f"{RENDER_PREFIX}/INDEX.json")) != sha256(body):
        raise SystemExit("the top-level INDEX.json exists with other bytes")
    rstore.put(f"{RENDER_PREFIX}/INDEX.json", body)
    print(json.dumps(dict(words=len(records), index_sha256=sha256(body), failed_acceptance=sum(not x["render"]["acceptance"] for x in records.values()))))
    return 0


# ---- package ---------------------------------------------------------------------------------------------------------------------

SHEET_COLUMNS = ("auditor_code", "code", "english_word", "sense", "flags", "q1_recording", "q2_avatar", "comment", "entered_by")


#: The engaged auditors, committed before any sheet is returned (coordinator, 2026-12-31): R01, the project's existing pilot rater.
#: ``apply`` refuses any other list; adding an auditor needs a commit made before that auditor's sheet is returned, and the rule's
#: addendum lists exactly these codes.
ENGAGED_AUDITORS = ("R01",)
AVATAR_FLAG = "avatar_check_failed"
AVATAR_NOTE = " — *the avatar did not pass its check: judge Q1 on the recording only*"
#: the audit's inputs, pinned (R2, beside the renders): the selection (codes, words, flags, sources; private) and the names
SELECTION_KEY = f"{RENDER_PREFIX}/selection.json"
SELECTION_SHA256: str | None = "54a27a88757242eaaf1d519bee13979d77a18943e986c71a0edce2dab2cdc3f7"
NAMES_KEY = f"{RENDER_PREFIX}/names.json"
NAMES_SHA256 = "371391a80e6e6c328b746cac40865d58191af556f792e4d54015511d16f2741f"


def finalize_main(a) -> int:
    """The renders' acceptance onto the selection (``AVATAR_FLAG``: the auditor judges Q1 on the recording only), then the selection
    stored write-once beside the renders; its SHA-256 is ``SELECTION_SHA256``."""
    from signtranslator.data import dm_bank_source as S
    cache = Path(a.cache_dir)
    rs = RenderStore(S.make_store(a.store))
    top = json.loads(rs.get(f"{RENDER_PREFIX}/INDEX.json"))
    failed = {c for c, x in top["clips"].items() if not x["acceptance"]}
    sel_path = cache / "audit_selection.json"
    sel = json.loads(sel_path.read_text())
    for r in sel["words"]:
        r["flags"] = [f for f in r["flags"] if f != AVATAR_FLAG] + ([AVATAR_FLAG] if r["code"] in failed else [])
    body = json.dumps(sel, indent=1, sort_keys=True).encode()
    sel_path.write_bytes(body)
    rs.put(SELECTION_KEY, body)
    print(json.dumps(dict(avatar_flagged=sorted(failed), sha256=sha256(body))))
    return 0


def sheet_pages(rows: list[dict], per_page: int = 25) -> str:
    template = (TEMPLATE_DIR / "ANSWER_SHEET.md").read_text()
    head, _, foot = template.partition("<!-- ROWS -->")
    pages = []
    for k in range(0, len(rows), per_page):
        lines = [f"| {r['code']} | **{r['lemma']}**{' (' + r['sense'] + ')' if r['sense'] else ''}{' *name*' if 'name' in r['flags'] else ''}"
                 f"{AVATAR_NOTE if AVATAR_FLAG in r['flags'] else ''} | Yes · No · Unsure | Yes · No · Unsure | |" for r in rows[k:k + per_page]]
        pages.append(head.replace("{PAGE}", f"{k // per_page + 1} of {(len(rows) + per_page - 1) // per_page}") + "\n".join(lines) + foot)
    return "\n\n<div style=\"page-break-after: always\"></div>\n\n".join(pages)


def package_main(a) -> int:
    import csv
    import io
    import zipfile
    cache, work = Path(a.cache_dir), Path(a.work_dir)
    sel_raw = (cache / "audit_selection.json").read_bytes()
    if sha256(sel_raw) != SELECTION_SHA256:
        raise SystemExit("the local selection is not the pinned one (SELECTION_SHA256)")
    sel = json.loads(sel_raw)
    rows = sel["words"]
    clips = work / "clips"
    missing = [r["code"] for r in rows if not (clips / f"{r['code']}.mp4").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips not rendered yet")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(SHEET_COLUMNS)
    for r in rows:
        w.writerow(["", r["code"], r["lemma"], r["sense"], ";".join(r["flags"]), "", "", "", ""])
    out = Path(a.out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("README.md", "AUDIT_GUIDE.md", "CONSENT_FORM.md", "SOURCES.md"):
            z.writestr(f"bank_audit/{name}", (TEMPLATE_DIR / name).read_text())
        z.writestr("bank_audit/ANSWER_SHEET.md", sheet_pages(rows))
        z.writestr("bank_audit/answer_sheet.csv", buf.getvalue())
        for r in rows:
            z.write(clips / f"{r['code']}.mp4", f"bank_audit/videos/{r['code']}.mp4")
    digest = sha256(out.read_bytes())
    from signtranslator.data import dm_bank_source as S
    RenderStore(S.make_store(a.store)).put(f"{RENDER_PREFIX}/package/bank_audit_{digest[:12]}.zip", out.read_bytes())
    print(json.dumps(dict(zip=str(out), sha256=digest, bytes=out.stat().st_size, words=len(rows))))
    return 0


# ---- the read's index after the audit ------------------------------------------------------------------------------------------------

AUDIT_MAX_REMOVED_SHARE = .20


def audited_index(index: dict, answers: dict[str, str], names) -> tuple[dict, dict]:
    """(the index the v7 read pins, a summary): ``answers`` {lemma: yes|no|unsure} over the audited words. 'no' and 'unsure' are removed;
    a name or acronym is kept only when audited yes; refused when more than ``AUDIT_MAX_REMOVED_SHARE`` of the audited words are removed
    (that share estimates the error rate of the unaudited words). The fill table loses every form of a removed word."""
    from signtranslator.generation import dm_bank as B
    bad = {w: a for w, a in answers.items() if a not in ("yes", "no", "unsure")}
    if bad:
        raise ValueError(f"answers must be yes, no or unsure: {sorted(bad)[:3]}")
    removed = {w for w, a in answers.items() if a != "yes"}
    share = len(removed) / max(1, len(answers))
    if share > AUDIT_MAX_REMOVED_SHARE:
        raise SystemExit(f"{share:.1%} of the audited words are 'no' or 'unsure' (> {AUDIT_MAX_REMOVED_SHARE:.0%}): the read does not run")
    names = {e["lemma"] for e in index["entries"].values() if is_name(e["lemma"], names) and answers.get(e["lemma"]) != "yes"}
    drop = removed | names
    entries = {k: e for k, e in index["entries"].items() if e["lemma"] not in drop}
    table = {f: lm for f, lm in index["table"].items() if lm not in drop}
    out = dict(index, entries=entries, table=table, audit=dict(removed=sorted(removed), unaudited_names_removed=sorted(names - removed),
                                                                audited=len(answers), base_index_sha256=INDEX_SHA256),
               counts=dict(index["counts"], words=len(entries), exemplars=sum(len(e["instances"]) for e in entries.values())))
    return out, dict(audited=len(answers), removed=len(removed), removed_share=round(share, 4), names_removed=len(names - removed),
                     words=len(entries))


AUDITED_INDEX_KEY = "acquisition/2026-12-29-v1/dm-news-bank-v1/s3/index-audited.json"


def read_answers(paths, auditors, selection: dict) -> dict[str, str]:
    """{code: yes|no|unsure} from the engaged auditors' entered ``answer_sheet.csv`` files (one file per auditor; every file's rows carry
    one auditor code, and the codes are exactly ``auditors``), keyed by the word's code (W001…), each row's English word checked against
    the selection. A word is yes only if every auditor's Q1 is yes; a blank Q1 is unsure."""
    import csv
    words = {r["code"]: r["lemma"] for r in selection["words"]}
    per: dict[str, list] = {}
    seen = []
    for path in paths:
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        codes = {r["auditor_code"].strip() for r in rows}
        if len(codes) != 1:
            raise SystemExit(f"{path}: one auditor per sheet, found {sorted(codes)}")
        seen.append(codes.pop())
        got = [r["code"] for r in rows]
        if sorted(got) != sorted(words) or len(set(got)) != len(got):
            raise SystemExit(f"{path}: the sheet does not answer exactly the audit list's codes")
        for r in rows:
            if r["english_word"] != words[r["code"]]:
                raise SystemExit(f"{path}: {r['code']} is not {r['english_word']!r} in the selection")
            per.setdefault(r["code"], []).append((r.get("q1_recording") or "unsure").strip().lower() or "unsure")
    if sorted(seen) != sorted(auditors) or len(set(seen)) != len(seen):
        raise SystemExit(f"the sheets are from {sorted(seen)}, not exactly the engaged auditors {sorted(auditors)}")
    return {c: "yes" if all(a == "yes" for a in v) else ("no" if "no" in v else "unsure") for c, v in per.items()}


def check_auditors(auditors) -> None:
    """The auditor list given to ``apply`` must be exactly the committed ``ENGAGED_AUDITORS``."""
    if sorted(auditors) != sorted(ENGAGED_AUDITORS) or len(set(auditors)) != len(auditors):
        raise SystemExit(f"the auditors {sorted(auditors)} are not the committed engaged auditors {list(ENGAGED_AUDITORS)}")


def check_answers(answers: dict, selection: dict) -> dict[str, str]:
    """{lemma: answer}: refused unless the answers cover exactly the selection's codes."""
    words = {r["code"]: r["lemma"] for r in selection["words"]}
    if set(answers) != set(words):
        raise SystemExit("the answers do not cover exactly the audit list")
    return {words[c]: a for c, a in answers.items()}


def apply_main(a) -> int:
    """The audit's answers applied (``audited_index``): the audited index stored under the bank's ``s3/`` and its SHA-256 printed for
    the rule's addendum (``dm_v7_read.AUDITED_INDEX_SHA256``)."""
    from signtranslator.data import dm_bank_source as S
    import rc_dm_bank as RDB
    cache = Path(a.cache_dir)
    inputs = load_inputs(cache)
    raw = S.make_store(a.store)
    rs = RenderStore(raw)
    names_raw, sel_raw = rs.get(NAMES_KEY), rs.get(SELECTION_KEY)
    if sha256(names_raw) != NAMES_SHA256 or SELECTION_SHA256 is None or sha256(sel_raw) != SELECTION_SHA256:
        raise SystemExit("names.json or selection.json is not the pinned one")
    names, sel = set(json.loads(names_raw)["names"]), json.loads(sel_raw)
    check_auditors(a.auditors)
    answers = check_answers(read_answers(a.answers, a.auditors, sel), sel)
    out, summary = audited_index(inputs["index"], answers, names)
    out["audit"]["auditors"] = sorted(a.auditors)
    body = json.dumps(out, sort_keys=True).encode()
    RDB.load_index(body, sha256(body))
    S.BankStore(raw).put(AUDITED_INDEX_KEY, body)
    print(json.dumps(dict(summary, sha256=sha256(body))))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("select", "names", "finalize", "render", "package"):
        q = sub.add_parser(name)
        q.add_argument("--cache-dir", required=True)
        q.add_argument("--store", default="r2")
        if name not in ("select", "names", "finalize"):
            q.add_argument("--work-dir", required=True)
        if name == "render":
            q.add_argument("--only", nargs="*", help="these codes only (a trial); the top-level INDEX.json is then not written")
        if name == "package":
            q.add_argument("--out-zip", required=True)
    q = sub.add_parser("apply")
    q.add_argument("--cache-dir", required=True)
    q.add_argument("--store", default="r2")
    q.add_argument("--answers", nargs="+", required=True, help="entered answer_sheet.csv files, one per auditor")
    q.add_argument("--auditors", nargs="+", required=True, help="the engaged auditors' codes: exactly ENGAGED_AUDITORS")
    a = p.parse_args(argv)
    return {"select": select_main, "names": names_main, "finalize": finalize_main, "render": render_main, "package": package_main,
            "apply": apply_main}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
