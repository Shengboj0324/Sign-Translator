"""L1 v3-R: the two gaps left before re-review (pre-registered: reports/fingerspelling_v3r_gaps.md).

    fingerspelling_v3r_gaps.py scan        --split-dir DIR --out DIR/scan.json      (eligible clips of fresh persons)
    fingerspelling_v3r_gaps.py select-gi2  --scan DIR/scan.json                     (-> reports/..._gi_r2_selection.json)
    fingerspelling_v3r_gaps.py gi2         --split-dir DIR --work-dir DIR [--workers 4]
    fingerspelling_v3r_gaps.py frozen      --split-dir DIR --work-dir DIR [--workers 4]

**GI-R2** (low-evidence letters): isolated-letter crops, exactly as GI-R, on clips of persons never used anywhere in
v3-R (rt-v1 gate and calibration, rt-v2 = GI-R, the 14 diagnostic persons), for every kept letter with fewer than 8
GI-R crops. Rule: a kept letter is graded only if its pooled GI-R + GI-R2 render accuracy is >= 0.70 on >= 8 crops;
otherwise NO GRADE (render-path evidence insufficient), report-only.

**Frozen-hold control**: the smoothness-v2 stretched sources with each letter's aligned hold replaced by the hold's
middle frame held exactly still for the authored hold duration; paired against the same clips' stretched, unfrozen
readings (smoothness-v2 arm A). Bounds as smoothness: gap UB <= 0.10, empty <= 5%.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PREFIX = "training-runs/fingerspelling-l1-v3/render-transfer"
SALT = "l1v3r-gi-r2-v1:"
GI2_SEED = 20261229
GI2 = dict(min_crops=8, min_accuracy=0.70, misread_cer=0.2, margins=(3, 10), min_presence=0.85, min_letters=3,
           seconds=(1.5, 8.0))
FROZEN = dict(gap_hi_max=0.10, max_empty=0.05, moving_letters="jz")
GI_R_KEPT = ROOT / "reports" / "fingerspelling_v3r_gi_r_kept_letters.json"
GI2_SELECTION = ROOT / "reports" / "fingerspelling_v3r_gi_r2_selection.json"
GRADED_FILE = ROOT / "reports" / "fingerspelling_v3r_graded_letters.json"
EXCLUDED_GI_R = "DEOR"


def used_persons() -> set:
    p = json.loads((ROOT / "reports" / "fingerspelling_render_transfer_persons_v2.json").read_text())
    s1 = json.loads((ROOT / "reports" / "fingerspelling_render_transfer_selection.json").read_text())
    s2 = json.loads((ROOT / "reports" / "fingerspelling_render_transfer_selection_v2.json").read_text())
    return ({i["person"] for i in s1["gate"] + s1["calibration"]} | {i["person"] for i in s2["gate"]}
            | set(p["diagnostic"]))


def targeted_letters() -> list[str]:
    kept = json.loads(GI_R_KEPT.read_text())
    return sorted(c for c, v in kept.items() if v["crops"] < GI2["min_crops"])


def graded_letters(gi_r: dict, gi_r2: dict) -> dict:
    """The rule: per kept letter, pooled GI-R (+ GI-R2 for targeted letters) render accuracy >= 0.70 on >= 8 crops."""
    out = {}
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if c in EXCLUDED_GI_R:
            out[c] = dict(graded=False, reason="NO GRADE (render path, GI-R)")
            continue
        a = gi_r.get(c, dict(crops=0, render_correct=0))
        b = gi_r2.get(c, dict(crops=0, render_correct=0))
        n, k = a["crops"] + b["crops"], a["render_correct"] + b["render_correct"]
        ok = n >= GI2["min_crops"] and k / n >= GI2["min_accuracy"]
        out[c] = dict(graded=ok, crops=n, render_correct=k, accuracy=k / n if n else None,
                      gi_r=a, gi_r2=b, reason=None if ok else "NO GRADE (render-path evidence insufficient)")
    return out


# ---- corpus -----------------------------------------------------------------------------------------------------------

def load_config(split_dir: Path):
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v2 as V2
    cfg = L1.load_config(ROOT / "configs" / "fingerspelling" / "l1_v3_draft.json")
    return cfg, V2.localise(cfg, split_dir)


def shard_keys(store, d):
    import fingerspelling_l1 as L1
    return sorted(k for k in store.list(L1.cache_prefix(d["studies"][0], "train", d.get("cache_root"))) if k.endswith(".npz"))


def corpus_of(split_dir: Path, shard_names: list[str]):
    import fingerspelling_l1 as L1
    cfg, d = load_config(split_dir)
    store = L1.r2_store()
    keys = {k.rsplit("/", 1)[-1][:-4]: k for k in shard_keys(store, d)}
    names = sorted(set(shard_names))
    c = L1.Corpus([store.get(keys[n]) for n in names], {"train"}, d, stretch_max=cfg["augment"]["stretch"][1])
    return c, names, d


def find(c, names, item):
    s = names.index(item["shard"])
    for e in c.entries:
        if e.shard == s and e.clip == item["clip"]:
            return e
    raise KeyError(item)


def cmd_scan(args) -> int:
    import fingerspelling_l1 as L1
    from signtranslator.data_engineering import fingerspelling_features as FF
    cfg, d = load_config(Path(args.split_dir))
    store = L1.r2_store()
    used = used_persons()
    rows, persons = [], set()
    for k in shard_keys(store, d):
        c = L1.Corpus([store.get(k)], {"train"}, d, stretch_max=cfg["augment"]["stretch"][1])
        for e in c.entries:
            persons.add(e.signer)
            if e.split != "train" or e.signer in used:
                continue
            rec = c.shards[0].index["clips"][e.clip]
            sec = (rec["frames"] - 1) / rec["fps"] if rec["fps"] else 0.
            letters = L1.letters_only(e.prompt)
            if len(letters) < GI2["min_letters"] or not GI2["seconds"][0] <= sec <= GI2["seconds"][1]:
                continue
            _, _, left, right = c.shards[0].clip(e.clip)
            hand = left if FF.dominant_slot_v2(np.asarray(left), np.asarray(right)) == "left" else right
            presence = float(FF.present(np.asarray(hand)).mean())
            if presence < GI2["min_presence"]:
                continue
            rows.append(dict(shard=k.rsplit("/", 1)[-1][:-4], clip=e.clip, video_name=rec["video_name"],
                             person=e.signer, letters=letters, presence=presence))
        del c
        gc.collect()
    Path(args.out).write_text(json.dumps(dict(train_persons=len(persons), used_persons=sorted(used), rows=rows)) + "\n")
    print(len(persons), len({r["person"] for r in rows}), len(rows))
    return 0


def cmd_select_gi2(args) -> int:
    """Every eligible fresh clip containing a targeted letter (ranked by a salted hash; all are taken: the pool is
    small). Deterministic from the scan."""
    scan = json.loads(Path(args.scan).read_text())
    target = targeted_letters()
    rows = [r for r in scan["rows"] if set(r["letters"].upper()) & set(target)]
    rows.sort(key=lambda r: hashlib.sha256(f"{SALT}{r['video_name']}:{r['clip']}".encode()).hexdigest())
    avail = {c: sum(c.lower() in r["letters"] for r in rows) for c in target}
    out = dict(rule=dict(salt=SALT, persons="train persons never used in v3-R (rt-v1, rt-v2/GI-R, diagnostic)",
                         **{k: v for k, v in GI2.items()}), targeted=target, clips=rows,
               fresh_persons=sorted({r["person"] for r in rows}), clips_containing=avail,
               scan_train_persons=scan["train_persons"])
    GI2_SELECTION.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(targeted="".join(target), clips=len(rows), persons=len(out["fresh_persons"]),
                          clips_containing=avail)))
    return 0


# ---- GI-R2 ------------------------------------------------------------------------------------------------------------

def cmd_gi2(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    import render_pool
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    sel = json.loads(GI2_SELECTION.read_text())
    store = L1.r2_store()
    T.once_marker(store, f"{PREFIX}/gi-r2/render-started.json",
                  dict(selection_sha256=hashlib.sha256(GI2_SELECTION.read_bytes()).hexdigest(),
                       prereg_sha256=hashlib.sha256((ROOT / "reports" / "fingerspelling_v3r_gaps.md").read_bytes()).hexdigest()),
                  resume=args.resume)                                     # BEFORE any render
    c, names, d = corpus_of(Path(args.split_dir), [r["shard"] for r in sel["clips"]])
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    work = Path(args.work_dir) / "gi-r2"
    jobs = []
    for item in sel["clips"]:
        dd = work / item["video_name"].replace("/", "_")
        if (dd / "hol").exists():
            continue
        if dd.exists():
            import shutil
            shutil.rmtree(dd)
        e = find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        state, _ = T.source_state(rec, pose, left, right, times, item["video_name"])
        jobs.append(dict(state=state, camera=camera, out_dir=str(dd), blender=str(args.blender), times=times))
    results = render_pool.run(jobs, args.workers, log=T.log)
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    entries = [find(c, names, i) for i in sel["clips"]]
    aligned = V3.align_entries(v2, c, entries, "cpu")["entries"]
    rng = np.random.default_rng(GI2_SEED)
    target = set(c0.lower() for c0 in sel["targeted"])
    rows, skipped = [], collections.Counter()
    for item, e in zip(sel["clips"], entries):
        a = aligned.get(f"{e.shard}:{e.clip}")
        if a is None:
            skipped["unaligned"] += 1
            continue
        if a["reading_cer"] > GI2["misread_cer"]:
            skipped["misread"] += 1
            continue
        text = V3.token_text(e)
        dd = work / item["video_name"].replace("/", "_")
        if (dd / "failed.txt").exists():
            skipped["render_failed"] += 1
            continue
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(dd, (w2, h2))
        for letter in sorted({text[k] for k in V3.letter_tokens(e)} & target):   # one crop per (clip, letter)
            occ = [k for k in V3.letter_tokens(e) if text[k] == letter]
            k = occ[int(rng.integers(len(occ)))]
            m_left, m_right = (int(rng.integers(GI2["margins"][0], GI2["margins"][1] + 1)) for _ in range(2))
            lo, hi = F3.crop_window(a["spans"], k, k, m_left, m_right)
            t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
            src = F3.crop_landmarks(np.asarray(pose), np.asarray(left), np.asarray(right), times, rec["fps"], t0, t1)
            ren = F3.crop_landmarks(p2, l2, r2, tr, float(1 / np.median(np.diff(tr))), t0, t1)
            if src is None or ren is None:
                skipped["no_hand"] += 1
                continue
            xs = []
            for (pp, ll, rr, tt), (w, h, f) in ((src, (rec["width"], rec["height"], float(rec["fps"]))),
                                                (ren, (w2, h2, float(1 / np.median(np.diff(tr)))))):
                xs.append(FF.features_v2(pp, ll, rr, w, h, f, times=tt, lowpass_hz=d.get("lowpass_hz"))[0])
            rows.append(dict(person=e.signer, letter=letter, video_name=item["video_name"], x=xs))
    reads = V3.read_features(v3, [x for r in rows for x in r["x"]], "cpu")
    per_crop = []
    for i, r in enumerate(rows):
        s, q = L1.letters_only(reads[2 * i]), L1.letters_only(reads[2 * i + 1])
        per_crop.append(dict(person=r["person"], letter=r["letter"], source=s, render=q))
    per_letter = {}
    for c0 in sel["targeted"]:
        rr = [p for p in per_crop if p["letter"] == c0.lower()]
        per_letter[c0] = dict(crops=len(rr), source_correct=sum(p["source"] == p["letter"] for p in rr),
                              render_correct=sum(p["render"] == p["letter"] for p in rr),
                              persons=len({p["person"] for p in rr}))
    graded = graded_letters(json.loads(GI_R_KEPT.read_text()), per_letter)
    out = dict(prereg="reports/fingerspelling_v3r_gaps.md", rule=GI2, targeted=sel["targeted"],
               clips=len(sel["clips"]), crops=len(per_crop), skipped=dict(skipped), per_letter=per_letter,
               per_crop=per_crop, graded=graded,
               graded_letters="".join(c0 for c0, v in graded.items() if v["graded"]),
               render_memory=render_pool.memory_summary(results))
    blob = json.dumps(out, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/gi-r2/result.json", blob)
    (ROOT / "reports" / "fingerspelling_v3r_gi_r2.json").write_bytes(blob + b"\n")
    GRADED_FILE.write_text(json.dumps(dict(source="GI-R (2035c4b) + GI-R2 (reports/fingerspelling_v3r_gi_r2.json)",
                                           rule=GI2, graded_letters=out["graded_letters"], letters=graded),
                                      indent=1, default=float) + "\n")
    print(json.dumps(dict(graded_letters=out["graded_letters"], per_letter=per_letter, skipped=dict(skipped))))
    return 0


# ---- frozen holds -----------------------------------------------------------------------------------------------------

def authored_hold_seconds(first: bool, last: bool) -> float:
    from signtranslator.generation import fingerspelling as fs
    return fs.HOLD_SECONDS + (fs.FIRST_EXTRA_SECONDS if first else 0.) + (fs.LAST_EXTRA_SECONDS if last else 0.)


def freeze_holds(local: np.ndarray, move: np.ndarray, holds: list[tuple[int, int, float]], fps: float = 30.):
    """``holds``: (start, end, seconds) in the stretched clip's frames (inclusive), in order. Each hold is replaced by
    its middle frame repeated for ``seconds``; frames between holds (the transitions) are kept as they are."""
    out_l, out_m, pos = [], [], 0
    for start, end, seconds in holds:
        start, end = max(start, pos), max(end, start)
        if start >= len(local):
            break
        end = min(end, len(local) - 1)
        out_l.append(local[pos:start])
        out_m.append(move[pos:start])
        mid = (start + end) // 2
        n = max(1, int(round(seconds * fps)))
        out_l.append(np.repeat(local[mid:mid + 1], n, axis=0))
        out_m.append(np.repeat(move[mid:mid + 1], n, axis=0))
        pos = end + 1
    out_l.append(local[pos:])
    out_m.append(move[pos:])
    return np.concatenate(out_l), np.concatenate(out_m)


def word_positions(text: str, letter_tokens: list[int]) -> dict:
    """Per letter token: (first in its word, last in its word); words are split by non-letters."""
    out = {}
    for k in letter_tokens:
        out[k] = (k == 0 or not text[k - 1].isalpha(), k == len(text) - 1 or not text[k + 1].isalpha())
    return out


def cmd_frozen(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    import fingerspelling_v3r_supplementary as SUP
    import render_pool
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.models import fingerspelling_ctc as M
    store = L1.r2_store()
    sig = json.loads(SUP.SV2_SIGMA_FILE.read_text())
    T.once_marker(store, f"{PREFIX}/frozen-hold/render-started.json",
                  dict(prereg_sha256=hashlib.sha256((ROOT / "reports" / "fingerspelling_v3r_gaps.md").read_bytes()).hexdigest()),
                  resume=args.resume)                                     # BEFORE any render
    src, d = SUP.sv2_sources(Path(args.split_dir), sig["authored"]["letters_per_second"])
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    work = Path(args.work_dir) / "frozen-hold"
    jobs, kept, frozen_stats = [], [], []
    for s in src:
        e = s["e"]
        a = s["aligned"]
        if a is None:
            continue                                                     # counted below (no aligned holds)
        text, toks = V3.token_text(e), V3.letter_tokens(e)
        pos = word_positions(text, toks)
        k = s["stretch"]
        holds = [(int(round(a["spans"][t]["first"] * k)), int(round(a["spans"][t]["last"] * k)),
                  authored_hold_seconds(*pos[t])) for t in toks if text[t] not in FROZEN["moving_letters"]]
        local, move = freeze_holds(s["hand"][0], s["hand"][1], holds)
        times = np.arange(len(local)) / FF.TARGET_FPS
        kept.append(s)
        frozen_stats.append(dict(holds=len(holds), frames_before=len(s["hand"][0]), frames_after=len(local)))
        dd = work / s["item"]["video_name"].replace("/", "_")
        if (dd / "hol").exists():
            continue
        if dd.exists():
            import shutil
            shutil.rmtree(dd)
        state, _ = T.source_state(s["rec"], s["pose"], s["left"], s["right"], times, s["item"]["video_name"],
                                  hand=(local, move, s["hand"][2]))
        jobs.append(dict(state=state, camera=camera, out_dir=str(dd), blender=str(args.blender), times=times))
    results = render_pool.run(jobs, args.workers, log=T.log)
    v3 = G.load_reader(store)
    first = json.loads((ROOT / "reports" / "fingerspelling_v3r_smoothness_v2.json").read_text())["readings"]
    order = {s["item"]["video_name"]: i for i, s in enumerate(src)}
    xs, refs, unfrozen, persons = [], [], [], []
    for s in kept:
        dd = work / s["item"]["video_name"].replace("/", "_")
        p2, l2, r2, w2, h2, t2 = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(dd, (w2, h2))
        xs.append(FF.features_v2(p2, l2, r2, w2, h2, float(1 / np.median(np.diff(t2))), times=t2,
                                 lowpass_hz=d.get("lowpass_hz"))[0])
        i = order[s["item"]["video_name"]]
        refs.append(first["refs"][i])
        unfrozen.append(first["A"][i])
        persons.append(s["e"].signer)
    hy = [L1.letters_only(h) for h in V3.read_features(v3, xs, "cpu")]
    pb = T.paired_bootstrap(persons, refs, unfrozen, hy)
    out = dict(prereg="reports/fingerspelling_v3r_gaps.md", clips=len(refs), unaligned=len(src) - len(kept),
               persons=pb["persons"], cer_unfrozen=M.cer(refs, unfrozen), cer_frozen=M.cer(refs, hy),
               gap=pb["gap"], gap_hi=pb["gap_hi"], frozen_empty_share=float(np.mean([not h for h in hy])),
               frozen=dict(median_holds=float(np.median([f["holds"] for f in frozen_stats])),
                           frames_ratio=float(np.median([f["frames_after"] / f["frames_before"] for f in frozen_stats]))),
               readings=dict(refs=refs, unfrozen=unfrozen, frozen=hy), render_memory=render_pool.memory_summary(results))
    out["passed"] = dict(gap=out["gap_hi"] <= FROZEN["gap_hi_max"], silence=out["frozen_empty_share"] <= FROZEN["max_empty"])
    out["all_passed"] = all(out["passed"].values())
    blob = json.dumps(out, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/frozen-hold/result.json", blob)
    (ROOT / "reports" / "fingerspelling_v3r_frozen_hold.json").write_bytes(blob + b"\n")
    print(json.dumps({k: out[k] for k in ("clips", "cer_unfrozen", "cer_frozen", "gap", "gap_hi", "frozen_empty_share",
                                          "passed", "frozen")}, default=float))
    return 0


# ---- confirmatory read on rt-v1's renders (pre-registered: reports/fingerspelling_v3r_confirm.md) ------------------

CONFIRM = dict(min_crops=8, wilson_lower_min=0.60, accuracy_min=0.70, precision_min=0.80, z=1.96, seed=20261230,
               margins=(3, 10), misread_cer=0.2, min_window_presence=0.85)
CONFIRM_NO_GRADE = "NO GRADE (low accuracy / low specificity, confirmatory read)"


def wilson_lower(k: int, n: int, z: float = CONFIRM["z"]) -> float | None:
    if n == 0:
        return None
    p = k / n
    return float((p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n))


def letter_table(rows: list[dict], letters: str = "abcdefghijklmnopqrstuvwxyz") -> dict:
    """Per letter: crops, render correct, accuracy and its Wilson lower bound, persons, and render-path precision (of
    crops whose render reading is exactly that one letter, the share truly that letter), over ALL crops."""
    out = {}
    for c in letters:
        mine = [r for r in rows if r["letter"] == c]
        labelled = [r for r in rows if r["render"] == c]
        k = sum(r["render"] == c for r in mine)
        out[c.upper()] = dict(crops=len(mine), render_correct=k, accuracy=k / len(mine) if mine else None,
                              wilson_lower=wilson_lower(k, len(mine)), persons=len({r["person"] for r in mine}),
                              labelled=len(labelled), precision=(sum(r["letter"] == c for r in labelled) / len(labelled)
                                                                 if labelled else None),
                              confused_as={x: n for x, n in collections.Counter(r["render"] for r in mine if r["render"] != c).most_common()},
                              emitted_for={x: n for x, n in collections.Counter(r["letter"] for r in labelled if r["letter"] != c).most_common()})
    return out


def confirm_rule(table: dict, graded_before: str) -> dict:
    """A letter graded before stays graded only if: >= 8 crops, Wilson lower >= 0.60, accuracy >= 0.70, precision >= 0.80."""
    out = {}
    for c in graded_before:
        t = table[c]
        ok = (t["crops"] >= CONFIRM["min_crops"] and t["accuracy"] is not None and t["accuracy"] >= CONFIRM["accuracy_min"]
              and t["wilson_lower"] >= CONFIRM["wilson_lower_min"] and t["precision"] is not None
              and t["precision"] >= CONFIRM["precision_min"])
        out[c] = dict(graded=bool(ok), **{k: t[k] for k in ("crops", "accuracy", "wilson_lower", "precision", "persons")})
    return out


def cmd_confirm(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    store = L1.r2_store()
    prereg = ROOT / "reports" / "fingerspelling_v3r_confirm.md"
    T.once_marker(store, f"{PREFIX}/confirm-rt-v1/read-started.json",
                  dict(prereg_sha256=hashlib.sha256(prereg.read_bytes()).hexdigest(),
                       graded_before_sha256=hashlib.sha256(GRADED_FILE.read_bytes()).hexdigest()))   # BEFORE any read
    graded_before = json.loads(GRADED_FILE.read_text())["graded_letters"]
    T.configure("v1")
    sel = json.loads(T.SELECTION_FILE.read_text())
    c, names, d = T.corpus(Path(args.split_dir))
    entries = [T.find(c, names, i) for i in sel["gate"]]
    v2 = V3.load_v2_checkpoint(store, "cpu")
    aligned = V3.align_entries(v2, c, entries, "cpu")["entries"]
    v3 = G.load_reader(store)
    rng = np.random.default_rng(CONFIRM["seed"])
    rows, skipped = [], collections.Counter()
    for item, e in zip(sel["gate"], entries):
        a = aligned.get(f"{e.shard}:{e.clip}")
        dd = Path(args.work_dir) / T.WORK_SUBDIR / item["video_name"].replace("/", "_")
        if a is None:
            skipped["unaligned"] += 1
            continue
        if a["reading_cer"] > CONFIRM["misread_cer"]:
            skipped["misread"] += 1
            continue
        hol = sorted((dd / "hol").glob("*.npz")) if (dd / "hol").exists() else []
        if not hol:
            skipped["render_missing"] += 1
            continue
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        slot = FF.canonical_v2(np.asarray(pose), np.asarray(left), np.asarray(right), rec["width"], rec["height"])["slot"]
        p2, l2, r2, w2, h2, tr = T.hol_arrays(hol[0])
        T.selfie_scope_check(dd, (w2, h2))
        text = V3.token_text(e)
        for k in V3.letter_tokens(e):                        # every letter token of the clip
            m_left, m_right = (int(rng.integers(CONFIRM["margins"][0], CONFIRM["margins"][1] + 1)) for _ in range(2))
            lo, hi = F3.crop_window(a["spans"], k, k, m_left, m_right)
            t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
            src = F3.crop_landmarks(np.asarray(pose), np.asarray(left), np.asarray(right), times, rec["fps"], t0, t1)
            ren = F3.crop_landmarks(p2, l2, r2, tr, float(1 / np.median(np.diff(tr))), t0, t1)
            if src is None or ren is None:
                skipped["no_hand"] += 1
                continue
            hand = src[1] if slot == "left" else src[2]
            if float(FF.present(np.asarray(hand)).mean()) < CONFIRM["min_window_presence"]:
                skipped["source_window_presence"] += 1
                continue
            xs = []
            for (pp, ll, rr, tt), (w, h, f) in ((src, (rec["width"], rec["height"], float(rec["fps"]))),
                                                (ren, (w2, h2, float(1 / np.median(np.diff(tr)))))):
                xs.append(FF.features_v2(pp, ll, rr, w, h, f, times=tt, lowpass_hz=d.get("lowpass_hz"))[0])
            rows.append(dict(person=e.signer, letter=text[k], video_name=item["video_name"], x=xs))
    reads = V3.read_features(v3, [x for r in rows for x in r["x"]], "cpu")
    per_crop = [dict(person=r["person"], letter=r["letter"], video_name=r["video_name"],
                     source=L1.letters_only(reads[2 * i]), render=L1.letters_only(reads[2 * i + 1]))
                for i, r in enumerate(rows)]
    table = letter_table(per_crop)
    decision = confirm_rule(table, graded_before)
    final = "".join(ch for ch, v in decision.items() if v["graded"])
    out = dict(prereg="reports/fingerspelling_v3r_confirm.md", rule=CONFIRM, graded_before=graded_before,
               crops=len(per_crop), persons=len({r["person"] for r in per_crop}), skipped=dict(skipped),
               render_accuracy=float(np.mean([r["render"] == r["letter"] for r in per_crop])),
               source_accuracy=float(np.mean([r["source"] == r["letter"] for r in per_crop])),
               table=table, decision=decision, graded_letters=final, stop=len(final) < 8, per_crop=per_crop)
    blob = json.dumps(out, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/confirm-rt-v1/result.json", blob)
    (ROOT / "reports" / "fingerspelling_v3r_confirm.json").write_bytes(blob + b"\n")
    g = json.loads(GRADED_FILE.read_text())
    for ch, v in decision.items():
        g["letters"][ch]["confirmatory"] = v
        if not v["graded"]:
            g["letters"][ch].update(graded=False, reason=CONFIRM_NO_GRADE)
    g.update(graded_letters=final, source=g["source"] + " + confirmatory rt-v1 read (reports/fingerspelling_v3r_confirm.json)",
             confirm_rule=CONFIRM)
    GRADED_FILE.write_text(json.dumps(g, indent=1, default=float) + "\n")
    print(json.dumps(dict(graded_letters=final, crops=len(per_crop), skipped=dict(skipped), decision=decision), default=float))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("scan")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_scan)
    c = sub.add_parser("select-gi2")
    c.add_argument("--scan", required=True)
    c.set_defaults(func=cmd_select_gi2)
    c = sub.add_parser("confirm")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.set_defaults(func=cmd_confirm)
    for name, fn in (("gi2", cmd_gi2), ("frozen", cmd_frozen)):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir", required=True)
        c.add_argument("--workers", type=int, default=4)
        c.add_argument("--resume", action="store_true")
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
