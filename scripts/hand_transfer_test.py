"""Hand-transfer ADOPTION test (rule: reports/hand_transfer_declared_test_draft.md, DRAFT until declared).

    hand_transfer_test.py code-digest
    hand_transfer_test.py draw      --split-dir DIR                       (-> reports/hand_transfer_test_draw.json)
    hand_transfer_test.py simulate  --dev-result FILE [--sims 1000]       (development power simulation)
    hand_transfer_test.py run       --declared-sha SHA --split-dir DIR --work-dir DIR [--workers 4]

Arms: TODAY (production transfer) and FIX (frozen V4: hand_transfer.compensate_hand(thumb="chain", knuckles="yz"),
right hand then left). Each drawn clip is rendered in both arms through the pinned selfie camera, re-extracted, and
every letter token is cropped at its v2-aligned span on the SOURCE (source-window presence >= 0.85); the source,
today and fix crops are read by frozen v3 (decides) and frozen v2 (second reader).

Decision (pure functions below; Student-t on per-person paired differences, every person weighted equally):
- T1: mean per-person accuracy gain (fix - today), one-sided 97.5% t lower bound >= +0.02;
- T2: per-person thumb-merge rate difference (merges per crop, fix - today), 97.5% t upper bound <=
  -0.35 x the mean per-person rate today;
- T3: per letter with >= 20 crops: harm is declared when the Holm-corrected (one-sided, family alpha 0.025) t test
  rejects "change >= -0.05" (equivalently: the Holm-level upper bound of the per-person change is below -0.05);
  any declared harm fails T3;
- V2: second reader (frozen v2): fail when the 97.5% t upper bound of the per-person accuracy change is below -0.02.
Report-only: T4 precision of A/N/O/M/L/I against the source; v2 per letter; anatomy; generated-signing displacement.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RULE_FILE = ROOT / "reports" / "hand_transfer_declared_test_draft.md"
DRAW_FILE = ROOT / "reports" / "hand_transfer_test_draw.json"
PREFIX = "training-runs/hand-transfer/adoption-v1"
SALT = "hand-transfer-adoption-v1:"
CLIPS_PER_PERSON = 20
#: Fixed before the draw: a person with fewer eligible clips is dropped; the test runs only if enough persons remain.
MIN_ELIGIBLE_CLIPS = 10
MIN_PERSONS = 18
ELIGIBLE = dict(min_letters=3, seconds=(1.5, 8.0), min_presence=0.85)
#: Pool: the 11 Route A test persons, the 7 Route A dev persons, competition participant 47, and the FSboard hold-out
#: signers fa10 and e2ca. e2ca is very likely competition participant 92 (the reviewer's check: 242 of 244 unique-phrase
#: hits); one source per person: e2ca comes from the FSboard extraction and participant 92 is not drawn.
CACHE_PERSONS_EXTRA = ("aslfs2023:47",)
CACHE_PERSONS_EXCLUDED = ("aslfs2023:92",)
FSBOARD_PERSONS = ("fa10", "e2ca")
FIX = dict(thumb="chain", knuckles="yz")
SIDES = ("Right", "Left")
BOUNDS = dict(alpha=0.025, t1_lower=0.02, t2_fraction=0.35, t3_min_crops=20, t3_harm=-0.05, v2_harm=-0.02,
              thumb_merges=(("s", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("t", "a")), t4_letters="ANOMLI",
              t4_margin=0.05)
SEED = 20261231
#: RC0's configured avatar code digest (rc_translate.avatar_code_digest: render_avatar.py and the whole avatar closure,
#: including rigged, dqs, makehuman_*, state_rig, canonical_skeleton, multichannel and rotations). The run refuses
#: unless the renderer here hashes to it.
AVATAR_CODE_DIGEST = "5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64"
#: The executed closure of the declared run (the decision, the fix, the reader and alignment, features, the rig path,
#: the extractor, the render path and its wrappers, the configs and split checks, the pinned JSON files).
CODE_FILES = (
    # decision, draw, run
    "scripts/hand_transfer_test.py", "scripts/hand_transfer_diag.py",
    # the fix
    "signtranslator/hand_transfer/__init__.py", "signtranslator/hand_transfer/compensation.py",
    "reports/hand_transfer_palm_model.json", "reports/hand_transfer_bone_ratios.json",
    # readers, alignment, crops
    "scripts/fingerspelling_l1.py", "scripts/fingerspelling_l1_v2.py", "scripts/fingerspelling_l1_v3.py",
    "scripts/fingerspelling_v3r_grade.py", "signtranslator/data_engineering/fingerspelling_v3.py",
    "signtranslator/models/fingerspelling_ctc.py",
    # features and the cache
    "signtranslator/data_engineering/fingerspelling_features.py", "signtranslator/data_engineering/fsboard.py",
    # source -> state -> rig
    "scripts/fingerspelling_render_transfer.py", "signtranslator/generation/fingerspelling.py",
    "signtranslator/data_engineering/video_landmarks.py", "signtranslator/data_engineering/landmark_kinematics.py",
    "signtranslator/avatar_render/retarget.py", "signtranslator/avatar_render/motion_filter.py",
    "signtranslator/avatar_render/collision.py", "signtranslator/avatar_render/motion_quality.py",
    "signtranslator/avatar_render/makehuman.py",
    # render and extraction
    "scripts/render_pool.py", "scripts/render_avatar.py", "scripts/render_avatar_selfie.py", "scripts/render_avatar_ht.py",
    "scripts/fingerspelling_render_transfer_diag.py", "scripts/fingerspelling_landmarks.py",
    "scripts/fingerspelling_render.py", "reports/fingerspelling_selfie_camera.json",
    "scripts/legacy_holistic_v3.py", "scripts/fingerspelling_landmarks_v3.py",
    # data: configs, split, hold-out
    "configs/fingerspelling/l1_v3_draft.json", "reports/asl_fingerspelling_2023_route_a_split.json",
    "scripts/fsboard_holdout.py", "reports/fsboard_holdout_v1_list.json",
)


def code_digest(root: Path = ROOT, files=CODE_FILES) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode() + b"\0" + (Path(root) / f).read_bytes() + b"\0")
    return h.hexdigest()


# ---- statistics (pure) --------------------------------------------------------------------------------------------

def t_bounds(values, alpha: float = BOUNDS["alpha"]) -> dict:
    """Mean and one-sided (1 - alpha) Student-t bounds over the given per-person values (None with < 2 persons)."""
    from scipy.stats import t as student
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return dict(n=len(v), mean=float(v.mean()) if len(v) else None, lower=None, upper=None, se=None)
    se = float(v.std(ddof=1) / np.sqrt(len(v)))
    q = float(student.ppf(1 - alpha, len(v) - 1))
    return dict(n=len(v), mean=float(v.mean()), lower=float(v.mean() - q * se), upper=float(v.mean() + q * se), se=se)


def harm_p(values, harm: float) -> float | None:
    """One-sided p of H0 "mean change >= harm" against "mean change < harm" (t test); None with < 2 persons."""
    from scipy.stats import t as student
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return None
    se = v.std(ddof=1) / np.sqrt(len(v))
    if se == 0:
        return 0. if v.mean() < harm else 1.
    return float(student.cdf((v.mean() - harm) / se, len(v) - 1))


def holm(pvalues: dict, alpha: float) -> dict:
    """Holm step-down: name -> rejected (harm declared)."""
    order = sorted((p, k) for k, p in pvalues.items() if p is not None)
    m, out, going = len(order), {k: False for k in pvalues}, True
    for i, (p, k) in enumerate(order):
        if going and p <= alpha / (m - i):
            out[k] = True
        else:
            going = False
    return out


def decide(rows: list[dict], fix: str = "fix", today: str = "today", source: str = "source", b: dict = BOUNDS) -> dict:
    """rows: per crop dict(person, letter, read={arm: letters-only reading}[, read_v2={...}])."""
    persons = sorted({r["person"] for r in rows})
    by = {p: [r for r in rows if r["person"] == p] for p in persons}

    def acc(rs, arm, key="read"):
        return float(np.mean([r[key][arm] == r["letter"] for r in rs])) if rs else None
    gains = [acc(by[p], fix) - acc(by[p], today) for p in persons]
    t1 = dict(t_bounds(gains, b["alpha"]), accuracy_today=acc(rows, today), accuracy_fix=acc(rows, fix))
    t1["passed"] = t1["lower"] is not None and t1["lower"] >= b["t1_lower"]

    def merge_rate(rs, arm):
        return sum(1 for r in rs for a, c in b["thumb_merges"] if r["letter"] == a and r["read"][arm] == c) / len(rs)
    rate_today = [merge_rate(by[p], today) for p in persons]
    diffs = [merge_rate(by[p], fix) - rt for p, rt in zip(persons, rate_today)]
    t2 = dict(t_bounds(diffs, b["alpha"]), mean_rate_today=float(np.mean(rate_today)))
    t2["bound"] = -b["t2_fraction"] * t2["mean_rate_today"]
    t2["passed"] = t2["upper"] is not None and t2["upper"] <= t2["bound"]
    letters, pvals = {}, {}
    for ch in "abcdefghijklmnopqrstuvwxyz":
        mine = [r for r in rows if r["letter"] == ch]
        if len(mine) < b["t3_min_crops"]:
            continue
        per = [acc([r for r in by[p] if r["letter"] == ch], fix) - acc([r for r in by[p] if r["letter"] == ch], today)
               for p in persons if any(r["letter"] == ch for r in by[p])]
        letters[ch.upper()] = dict(crops=len(mine), **t_bounds(per, b["alpha"]))
        pvals[ch.upper()] = harm_p(per, b["t3_harm"])
    rejected = holm(pvals, b["alpha"])
    for k in letters:
        letters[k].update(harm_p=pvals[k], harm_declared=rejected[k])
    t3 = dict(letters=letters, harm=[k for k, v in rejected.items() if v], passed=not any(rejected.values()),
              family=len([p for p in pvals.values() if p is not None]),
              prominent={k: letters.get(k) for k in "DMT"})          # the weakest letters on development data
    out = dict(persons=len(persons), crops=len(rows), T1=t1, T2=t2, T3=t3)
    if all("read_v2" in r for r in rows):
        g2 = [acc(by[p], fix, "read_v2") - acc(by[p], today, "read_v2") for p in persons]
        v2 = dict(t_bounds(g2, b["alpha"]))
        v2["passed"] = v2["upper"] is None or v2["upper"] >= b["v2_harm"]
        v2["per_letter"] = {ch.upper(): dict(n=sum(r["letter"] == ch for r in rows),
                                             today=acc([r for r in rows if r["letter"] == ch], today, "read_v2"),
                                             fix=acc([r for r in rows if r["letter"] == ch], fix, "read_v2"))
                            for ch in "abcdefghijklmnopqrstuvwxyz" if any(r["letter"] == ch for r in rows)}
        out["V2"] = v2
    else:
        out["V2"] = dict(passed=None, note="no second-reader readings")

    def precision(arm, ch):
        lab = [r for r in rows if r["read"][arm] == ch]
        return sum(r["letter"] == ch for r in lab) / len(lab) if lab else None
    out["T4_report_only"] = {ch.upper(): dict(today=precision(today, ch.lower()), fix=precision(fix, ch.lower()),
                                              source=precision(source, ch.lower()))
                             for ch in b["t4_letters"]} if all(source in r["read"] for r in rows) else None
    if out["T4_report_only"]:
        for v in out["T4_report_only"].values():
            v["gap_to_source"] = None if v["fix"] is None or v["source"] is None else v["source"] - v["fix"]
    out["adopt"] = bool(t1["passed"] and t2["passed"] and t3["passed"] and out["V2"]["passed"] is not False)
    return out


# ---- development power simulation ----------------------------------------------------------------------------------

def simulate(dev_rows: list[dict], persons_per_draw: int = 21, clips_per_person: int = CLIPS_PER_PERSON,
             sims: int = 1000, seed: int = 0, fix: str = "V4", today: str = "S3", source: str = "S0") -> dict:
    """Adoption probability under exactly this design: random draws of persons from the development persons, each
    person's clips resampled with replacement to ``clips_per_person``; the decision as declared."""
    rng = np.random.default_rng(seed)
    clips = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in dev_rows:
        clips[r["person"]][r["clip"]].append(r)
    persons = sorted(clips)
    tally = collections.Counter()
    for _ in range(sims):
        pick = rng.choice(len(persons), size=min(persons_per_draw, len(persons)), replace=False)
        rows = []
        for k in pick:
            p = persons[k]
            ids = sorted(clips[p])
            for j, c in enumerate(rng.integers(0, len(ids), clips_per_person)):
                for r in clips[p][ids[c]]:
                    rr = dict(r, read={"fix": r["read"][fix], "today": r["read"][today], "source": r["read"][source]})
                    if "read_v2" in r:
                        rr["read_v2"] = {"fix": r["read_v2"][fix], "today": r["read_v2"][today]}
                    rows.append(rr)
        d = decide(rows)
        tally["adopt"] += d["adopt"]
        for k in ("T1", "T2", "T3", "V2"):
            tally[k] += bool(d[k]["passed"])
        for ch in d["T3"]["harm"]:
            tally["harm:" + ch] += 1
    return dict(sims=sims, persons_per_draw=persons_per_draw, clips_per_person=clips_per_person,
                dev_persons=len(persons), adoption_probability=tally["adopt"] / sims,
                pass_rates={k: tally[k] / sims for k in ("T1", "T2", "T3", "V2")},
                harm_declared_rates={k[5:]: v / sims for k, v in sorted(tally.items()) if k.startswith("harm:")})


def cmd_simulate(args) -> int:
    d = json.loads(Path(args.dev_result).read_text())
    out = simulate(d["per_crop"], sims=args.sims)
    out["note"] = ("development oracle crops (no render), rt-v1/rt-v2 non-fit persons and the 12 fit persons with crops; "
                   "the bounds were NOT tuned to this result")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0


# ---- draw (no reader) ---------------------------------------------------------------------------------------------

def eligible_clip(prompt: str, seconds: float, presence: float) -> bool:
    """rt-v2's eligibility: at least 3 letters, 1.5-8 s, the spelling hand present on at least 85% of frames."""
    import fingerspelling_l1 as L1
    return (len(L1.letters_only(prompt)) >= ELIGIBLE["min_letters"] and ELIGIBLE["seconds"][0] <= seconds <= ELIGIBLE["seconds"][1]
            and presence >= ELIGIBLE["min_presence"])


def verify_holdout(store, s3_head=None) -> dict:
    """The FSboard hold-out is complete and intact: the MANIFEST lists every video of the committed list; each stored
    video has the list's size and MD5 (the R2 ETag of a single-part upload) and its extraction exists."""
    import fsboard_holdout as FH
    rows = json.loads(FH.LIST_FILE.read_text())["rows"]
    manifest = json.loads(store.get(FH.PREFIX + "MANIFEST.json"))
    if manifest.get("videos") != len(rows) or set(manifest.get("files", {})) != {r["name"] for r in rows}:
        raise SystemExit("ALERT the FSboard hold-out manifest does not list every video of the committed list")
    if manifest.get("list_sha256") != hashlib.sha256(FH.LIST_FILE.read_bytes()).hexdigest():
        raise SystemExit("ALERT the hold-out manifest was written for another list")
    head = s3_head or (lambda key: store.s3.head_object(Bucket=store.bucket, Key=key))
    bad = []
    for r in rows:
        v = head(FH.VIDEO_PREFIX + r["name"])
        if int(v["ContentLength"]) != r["bytes"] or v["ETag"].strip('"') != r["md5"]:
            bad.append(r["name"])
        head(FH.HOLISTIC_PREFIX + r["name"][:-4] + ".npz")
    if bad:
        raise SystemExit(f"ALERT {len(bad)} hold-out videos differ from the list (size or MD5): {bad[:5]}")
    return dict(videos=len(rows), verified=True)


def rank(name: str) -> str:
    return hashlib.sha256(f"{SALT}{name}".encode()).hexdigest()


def cache_pool(split_dir: Path):
    """Every Route A test/dev clip and participant 47's clips in the competition cache (index and presence only)."""
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v2 as V2
    import signtranslator.data_engineering.fsboard as FSB
    from signtranslator.data_engineering import fingerspelling_features as FF
    cfg = L1.load_config(ROOT / "configs" / "fingerspelling" / "l1_v3_draft.json")
    d = V2.localise(cfg, split_dir)
    store = L1.r2_store()
    rules = L1.route_rules(d)
    keys = sorted(k for k in store.list(L1.cache_prefix(d["studies"][0], "train", d.get("cache_root"))) if k.endswith(".npz"))
    out = []
    for k in keys:
        sh = FSB.CachedShard.from_bytes(store.get(k))
        for i, rec in enumerate(sh.index["clips"]):
            key = FSB.record_key(rec)
            who = rules.person(rec, key)
            if who in CACHE_PERSONS_EXCLUDED:
                continue
            split = rules.split(rec["split"], who) if who not in rules.excluded and key not in rules.excluded else "excluded"
            if not (split in ("test", "dev") or who in CACHE_PERSONS_EXTRA):
                continue
            sec = (rec["frames"] - 1) / rec["fps"] if rec["fps"] else 0.
            if not eligible_clip(rec["prompt"], sec, 1.0):              # letters and length first (cheap)
                continue
            _, _, left, right = sh.clip(i)
            hand = left if FF.dominant_slot_v2(np.asarray(left), np.asarray(right)) == "left" else right
            if not eligible_clip(rec["prompt"], sec, float(FF.present(np.asarray(hand)).mean())):
                continue
            out.append(dict(source="cache", shard=k.rsplit("/", 1)[-1][:-4], clip=i, video_name=rec["video_name"],
                            person=who, route_split=split))
        del sh
    return out


def fsboard_pool(store):
    """The FSboard hold-out clips (our extraction), with eligibility from the extraction (no reader)."""
    import fsboard_holdout as FH
    from signtranslator.data_engineering import fingerspelling_features as FF
    manifest = json.loads(store.get(FH.PREFIX + "MANIFEST.json"))
    if manifest.get("videos") != len(json.loads(FH.LIST_FILE.read_text())["rows"]):
        raise SystemExit("ALERT the FSboard hold-out manifest is incomplete")
    del manifest
    phrases = fsboard_phrases(store)
    out = []
    for r in json.loads(FH.LIST_FILE.read_text())["rows"]:
        phrase = phrases[r["name"]]
        if hashlib.sha256(phrase.encode()).hexdigest() != r["phrase_sha256"]:
            raise SystemExit(f"ALERT {r['name']}: phrase differs from the committed list")
        pose, left, right, _, _, times = fsboard_arrays(store, r["name"])
        sec = float(times[-1] - times[0]) if len(times) > 1 else 0.
        hand = left if FF.dominant_slot_v2(np.asarray(left), np.asarray(right)) == "left" else right
        if not eligible_clip(phrase, sec, float(FF.present(np.asarray(hand)).mean())):
            continue
        out.append(dict(source="fsboard", name=r["name"], video_name=r["name"], person=f"fsboard:{r['signer']}"))
    return out


def fsboard_arrays(store, name: str):
    """(pose, left, right, width, height, times) of one hold-out clip from our stored extraction."""
    import io
    import fsboard_holdout as FH
    from signtranslator.data_engineering import fingerspelling_features as FF
    z = np.load(io.BytesIO(store.get(FH.HOLISTIC_PREFIX + name[:-4] + ".npz")))
    pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
    w, h = (int(v) for v in z["size"])
    return pose, left, right, w, h, np.asarray(z["times"], dtype=np.float64)


def fsboard_phrases(store) -> dict:
    import fsboard_holdout as FH
    out = {}
    for signer, study in FH.PERSONS.items():
        meta = json.loads(store.get(f"acquisition/2026-10-17-v1/fsboard-v1/{study}/metadata/{study}-train.json"))
        out.update({e["clipFilename"]: e["phrase"] for e in meta if e["signerId"] == signer})
    return out


def draw(pool: list[dict], expected_persons: int | None = None) -> dict:
    """``CLIPS_PER_PERSON`` clips per person, ranked by the salted hash (deterministic); persons with fewer than
    ``MIN_ELIGIBLE_CLIPS`` eligible clips are dropped; the test may run only with at least ``MIN_PERSONS`` left."""
    by = collections.defaultdict(list)
    for c in pool:
        by[c["person"]].append(c)
    eligible = {p: len(v) for p, v in sorted(by.items())}
    kept = [p for p in sorted(by) if eligible[p] >= MIN_ELIGIBLE_CLIPS]
    picked = []
    for p in kept:
        picked += sorted(by[p], key=lambda c: rank(f"{c['video_name']}:{c.get('clip', '')}"))[:CLIPS_PER_PERSON]
    return dict(salt=SALT, clips_per_person=CLIPS_PER_PERSON, eligibility=ELIGIBLE, min_eligible_clips=MIN_ELIGIBLE_CLIPS,
                min_persons=MIN_PERSONS, eligible_per_person=eligible, dropped=[p for p in sorted(by) if p not in kept],
                persons=len(kept), runs=len(kept) >= MIN_PERSONS,
                per_person={p: min(eligible[p], CLIPS_PER_PERSON) for p in kept}, clips=picked)


def cmd_draw(args) -> int:
    import fingerspelling_l1 as L1
    pool = cache_pool(Path(args.split_dir)) + (fsboard_pool(L1.r2_store()) if not args.cache_only else [])
    out = draw(pool)
    out["part"] = "cache persons only (the FSboard hold-out is drawn once its MANIFEST exists)" if args.cache_only else "complete"
    target = DRAW_FILE.with_name("hand_transfer_test_draw_cache.json") if args.cache_only else DRAW_FILE
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "clips"}))
    return 0


# ---- the declared run ------------------------------------------------------------------------------------------------

def declared_rule(declared_sha: str, path: Path = RULE_FILE) -> None:
    text = Path(path).read_text()
    if "Status: DECLARED" not in text:
        raise SystemExit("ALERT the adoption rule is not declared")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != declared_sha:
        raise SystemExit("ALERT the rule's SHA-256 differs from --declared-sha")
    import re
    m = re.search(r"Code digest:\s*`([0-9a-f]{64})`", text)
    if not m or m.group(1) != code_digest():
        raise SystemExit("ALERT the rule does not pin this code (code digest)")
    import rc_translate
    if rc_translate.avatar_code_digest() != AVATAR_CODE_DIGEST:
        raise SystemExit("ALERT the avatar renderer's code differs from RC0's configured avatar code digest")
    d = re.search(r"Draw SHA-256:\s*`([0-9a-f]{64})`", text)
    if not d or d.group(1) != hashlib.sha256(DRAW_FILE.read_bytes()).hexdigest():
        raise SystemExit("ALERT the rule does not pin this draw (draw SHA-256)")
    if not json.loads(DRAW_FILE.read_text()).get("runs"):
        raise SystemExit("ALERT the draw left fewer than the minimum persons: the test does not run")


def arm_motion(av, state, arm: str):
    """The retargeted motion of one arm (production path; the fix applied to both hands for FIX)."""
    from signtranslator.hand_transfer import compensation as HT
    import hand_transfer_diag as D
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.retarget import retarget_state
    filled, _ = fill_gaps(state)
    m = retarget_state(av.rig, av.binding, filter_state(filled, FILTER_V1), allow_inferred=True, face_units=av.face_units)
    if arm == "fix":
        for side in SIDES:
            m = HT.compensate_hand(av.rig, m, D.palm_model(), D.bone_ratios(), side=side, **FIX)
    return apply_correction(av.rig, av.field, m)


def load_source(store, item: dict, shards: dict):
    """(rec, pose, left, right, times, prompt) of one drawn clip, from the cache or the FSboard hold-out extraction."""
    import signtranslator.data_engineering.fsboard as FSB
    if item["source"] == "cache":
        if item["shard"] not in shards:
            if "_keys" not in shards:
                shards["_keys"] = [k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/")
                                   if k.endswith(".npz") and "/cache" in k]
            key = next(k for k in shards["_keys"] if k.endswith("/" + item["shard"] + ".npz"))
            shards[item["shard"]] = FSB.CachedShard.from_bytes(store.get(key))
        sh = shards[item["shard"]]
        rec = dict(sh.index["clips"][item["clip"]])
        rec2, pose, left, right = sh.clip(item["clip"])
        times = sh.times(item["clip"])
        return rec, np.asarray(pose), np.asarray(left), np.asarray(right), np.asarray(times), rec["prompt"]
    pose, left, right, w, h, times = fsboard_arrays(store, item["name"])
    fps = float(1 / np.median(np.diff(times))) if len(times) > 1 else 30.
    if "_phrases" not in shards:
        shards["_phrases"] = fsboard_phrases(store)
    phrase = shards["_phrases"][item["name"]]
    return dict(width=w, height=h, fps=fps, video_name=item["name"]), pose, left, right, times, phrase


def align(v2, x: np.ndarray, prompt: str):
    """v2's forced alignment of a whole clip's features: (spans, reading CER) or None."""
    import fingerspelling_l1_v2 as V2m
    import fingerspelling_l1_v3 as V3
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    from signtranslator.models.fingerspelling_ctc import edit_distance, encode
    ids, _ = encode(prompt)                                     # (token ids, characters dropped)
    lp = V3.batched_log_probs(v2, {0: x}, "cpu").get(0)
    path = F3.forced_align(lp, ids) if lp is not None else None
    if path is None:
        return None
    reading = V2m.greedy_from_log_probs(lp)
    from signtranslator.models.fingerspelling_ctc import decode
    ref = decode(ids)
    return F3.token_spans(path, lp, ids), edit_distance(ref, reading) / max(1, len(ref)), ref


def anatomy_report(points: np.ndarray, rest_points: np.ndarray) -> dict:
    """Report-only checks of one rig hand over a clip, (T, 21, 3) posed and (21, 3) rest points:
    - thumb length (CMC -> tip along the chain) against the rig's rest thumb (rotations cannot change it: a check
      that nothing scales);
    - joint-limit violations: flexion outside [-30, 100] degrees at finger MCP, [0, 120] at PIP, [0, 95] at DIP,
      measured as the signed angle between consecutive bones;
    - collisions: frames where segments of two different fingers (thumb included) come within 0.12 dm (about one
      finger thickness) away from the palm."""
    def seg_dist(a0, a1, b0, b1):
        """Closest distance between segments a0-a1 and b0-b1 per frame (clamped closest-point parameters)."""
        u, v, w0 = a1 - a0, b1 - b0, a0 - b0
        a, b, c = (u * u).sum(-1), (u * v).sum(-1), (v * v).sum(-1)
        d, e = (u * w0).sum(-1), (v * w0).sum(-1)
        s = np.clip((b * e - c * d) / np.maximum(a * c - b * b, 1e-12), 0, 1)
        t = np.clip((b * s + e) / np.maximum(c, 1e-12), 0, 1)
        s = np.clip((b * t - d) / np.maximum(a, 1e-12), 0, 1)
        return np.linalg.norm(w0 + s[:, None] * u - t[:, None] * v, axis=-1)
    chains = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
    thumb = sum(np.linalg.norm(points[:, b] - points[:, a], axis=-1) for a, b in zip(chains[0][:-1], chains[0][1:]))
    thumb_rest = sum(np.linalg.norm(rest_points[b] - rest_points[a]) for a, b in zip(chains[0][:-1], chains[0][1:]))
    limits = {0: (-30., 100.), 1: (0., 120.), 2: (0., 95.)}
    viol = 0
    for ch in chains[1:]:
        bones = [points[:, ch[0]] - points[:, 0]] + [points[:, b] - points[:, a] for a, b in zip(ch[:-1], ch[1:])]
        for k in range(3):
            a, b = bones[k], bones[k + 1]
            cos = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)
            ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
            lo, hi = limits[k]
            viol += int(((ang < lo) | (ang > hi)).sum())
    collide = np.zeros(len(points), dtype=bool)
    for i in range(5):
        for j in range(i + 1, 5):
            for a0, a1 in zip(chains[i][1:-1], chains[i][2:]):
                for b0, b1 in zip(chains[j][1:-1], chains[j][2:]):
                    collide |= seg_dist(points[:, a0], points[:, a1], points[:, b0], points[:, b1]) < 0.12
    return dict(frames=len(points), thumb_length_ratio=float(np.median(thumb) / thumb_rest),
                joint_limit_violations=viol, collision_frames=int(collide.sum()),
                collision_share=float(collide.mean()) if len(points) else 0.)


def run_declared(args) -> dict:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    import render_pool
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import rest_landmarks
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    declared_rule(args.declared_sha)
    store = L1.r2_store()
    verify_holdout(store)                                                     # hold-out complete and intact
    drawn = json.loads(DRAW_FILE.read_text())["clips"]
    T.once_marker(store, f"{PREFIX}/started.json", dict(rule_sha256=args.declared_sha, code_digest=code_digest(),
                                                        draw_sha256=hashlib.sha256(DRAW_FILE.read_bytes()).hexdigest()),
                  resume=args.resume)                                     # BEFORE any render
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    work = Path(args.work_dir)
    shards, sources, jobs = {}, [], []
    for item in drawn:
        rec, pose, left, right, times, prompt = load_source(store, item, shards)
        state, _ = T.source_state(rec, pose, left, right, times, item["video_name"])
        sources.append((item, rec, pose, left, right, times, prompt, state))
        for arm in ("today", "fix"):
            dd = work / arm / item["video_name"].replace("/", "_")
            if not (dd / "hol").exists():
                jobs.append(dict(state=state, camera=camera, out_dir=str(dd), blender=str(args.blender), times=times,
                                 arm=arm))
    render_pool.run(jobs, args.workers, log=T.log)
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rng = np.random.default_rng(SEED)
    rows, skipped = [], collections.Counter()
    av = T.Avatar()
    _, _, rh = rest_landmarks(av.rig)
    anatomy = {arm: collections.defaultdict(list) for arm in ("today", "fix")}
    for item, rec, pose, left, right, times, prompt, state in sources:
        for arm in ("today", "fix"):
            motion, _ = arm_motion(av, state, arm)
            g = forward_kinematics(av.rig, motion.local_rotations)
            for side in SIDES:
                rep = anatomy_report(av.hand_points(g, side), rh[side][0][0])
                for k, v in rep.items():
                    anatomy[arm][f"{side}:{k}"].append(v)
        x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times, lowpass_hz=12.0)[0]
        a = align(v2, x, prompt)
        if a is None:
            skipped["unaligned"] += 1
            continue
        spans, cer, text = a
        if cer > 0.2:
            skipped["misread"] += 1
            continue
        cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
        arrays = {}
        for arm in ("today", "fix"):
            dd = work / arm / item["video_name"].replace("/", "_")
            if (dd / "failed.txt").exists():
                arrays = None
                break
            p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
            T.selfie_scope_check(dd, (w2, h2))
            arrays[arm] = (p2, l2, r2, w2, h2, tr)
        if arrays is None:
            skipped["render_failed"] += 1
            continue
        for k in [i for i, ch in enumerate(text) if ch.isalpha()]:
            m_l, m_r = (int(rng.integers(3, 11)) for _ in range(2))
            lo, hi = F3.crop_window(spans, k, k, m_l, m_r)
            t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
            src = F3.crop_landmarks(pose, left, right, times, float(rec["fps"]), t0, t1)
            if src is None:
                skipped["no_hand"] += 1
                continue
            hand = src[1] if cc["slot"] == "left" else src[2]
            if float(FF.present(np.asarray(hand)).mean()) < ELIGIBLE["min_presence"]:
                skipped["source_window_presence"] += 1
                continue
            xs = {"source": FF.features_v2(*src[:3], rec["width"], rec["height"], float(rec["fps"]), times=src[3],
                                           lowpass_hz=12.0)[0]}
            for arm, (p2, l2, r2, w2, h2, tr) in arrays.items():
                ren = F3.crop_landmarks(p2, l2, r2, tr, float(1 / np.median(np.diff(tr))), t0, t1)
                if ren is None:
                    break
                xs[arm] = FF.features_v2(*ren[:3], w2, h2, float(1 / np.median(np.diff(tr))), times=ren[3], lowpass_hz=12.0)[0]
            if len(xs) != 3:
                skipped["no_render_hand"] += 1
                continue
            rows.append(dict(person=item["person"], letter=text[k], clip=item["video_name"], x=xs))
    for key, model in (("read", v3), ("read_v2", v2)):
        for arm in ("source", "today", "fix"):
            reads = V3.read_features(model, [r["x"][arm] for r in rows], "cpu")
            for r, rd in zip(rows, reads):
                r.setdefault(key, {})[arm] = L1.letters_only(rd)
    for r in rows:
        r.pop("x")
    result = dict(rule_sha256=args.declared_sha, code_digest=code_digest(), decision=decide(rows), skipped=dict(skipped),
                  anatomy_report_only={arm: {k: (float(np.median(v)) if "ratio" in k or "share" in k else int(np.sum(v)))
                                             for k, v in d.items()} for arm, d in anatomy.items()},
                  left_hand_reader_effect="unmeasured: the transfer path spells with the avatar's right hand; the left "
                                          "hand's compensation is measured only by the generated-signing displacement",
                  generated_report_only=generated_measure(store, Path(args.work_dir) / "generated", av),
                  per_crop=rows, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    blob = json.dumps(result, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/result.json", blob)
    (ROOT / "reports" / "hand_transfer_adoption_result.json").write_bytes(blob + b"\n")
    return result


GENERATED_SALT = "hand-transfer-test-v1-generated:"
DEV_GENERATED_SALT = "hand-transfer-generated:"


def generated_measure(store, work: Path, av) -> dict:
    """Report-only: thumb-tip displacement on a fresh salted 100 RC0 v4 word states (the 100 development words
    excluded), today against the fix, both hands; no reader."""
    import hand_transfer_diag as D
    from signtranslator.pose.multichannel import MultichannelMotion
    dev = [w for w, _, _ in D.cache_states(store, list(D.RC0_V4_CACHES), 100, work / "dev-list", salt=DEV_GENERATED_SALT)]
    rows = {}
    for word, path, sha in D.cache_states(store, list(D.RC0_V4_CACHES), 100, work, salt=GENERATED_SALT, exclude=dev):
        state = MultichannelMotion.load(path, expected_sha256=sha)
        rows[word] = {side: D.intended_vs_rig(av, state, "V4", side=side, both_hands=True) for side in SIDES}
    summary = {side: {arm: {k: float(np.median([r[side][arm][k] for r in rows.values()])) for k in ("thumb", "thumb_tip_p90")}
                      for arm in ("production", "compensated")} for side in SIDES}
    return dict(words=len(rows), summary=summary, excluded_development_words=len(dev))


def cmd_run(args) -> int:
    """After declaration only."""
    out = run_declared(args)
    print(json.dumps(dict(adopt=out["decision"]["adopt"], persons=out["decision"]["persons"], crops=out["decision"]["crops"])))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("code-digest")
    c.set_defaults(func=lambda a: print(code_digest()) or 0)
    c = sub.add_parser("draw")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--cache-only", action="store_true")
    c.set_defaults(func=cmd_draw)
    c = sub.add_parser("simulate")
    c.add_argument("--dev-result", required=True)
    c.add_argument("--sims", type=int, default=1000)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_simulate)
    c = sub.add_parser("run")
    c.add_argument("--declared-sha", required=True)
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--resume", action="store_true")
    c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    c.set_defaults(func=cmd_run)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
