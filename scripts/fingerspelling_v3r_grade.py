"""Instrument L1 v3-R: grade the AUTHORED fingerspelling alphabet through the phone-selfie grading camera with the
frozen v3 reader (rule: reports/fingerspelling_instrument_rule_v3r.md, DRAFT until declared).

    fingerspelling_v3r_grade.py make-spec   [--out reports/fingerspelling_v3r_grading_spec.json]   (deterministic)
    fingerspelling_v3r_grade.py code-digest
    fingerspelling_v3r_grade.py preflight   --phase dev|final --declared-sha SHA
    fingerspelling_v3r_grade.py grade       --phase dev|final --declared-sha SHA --work-dir DIR

**Pre-registered** (the spec file is in the code digest, so the declaration pins it): the items, the render variants
of each phase, the verdict rules, the discrimination controls and every bound. DEV variants grade during development
(repeatable; each run writes a new timestamped result); FINAL variants are separate and are read ONCE per alphabet
version (a once-only start marker is written BEFORE any FINAL render).

**Scope enforced in code:** every graded render must carry the pinned selfie camera (``camera.selfie`` in the bundle,
equal to reports/fingerspelling_selfie_camera.json) and come out of the extractor at the camera's 720 x 1280; anything
else is refused (:func:`check_selfie`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RULE_FILE = ROOT / "reports" / "fingerspelling_instrument_rule_v3r.md"
SPEC_FILE = ROOT / "reports" / "fingerspelling_v3r_grading_spec.json"
CAMERA_FILE = ROOT / "reports" / "fingerspelling_selfie_camera.json"
RUN_PREFIX = "training-runs/fingerspelling-l1-v3r"
V3_CHECKPOINT_KEY = "training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt"
V3_CHECKPOINT_SHA256 = "6ff25828430c2ed9b0162fbaeee4127f9c063406eda2455631b38a1d69b3bd84"
#: The grading path the declaration pins (their bytes; the authored alphabet itself is graded, not pinned: its
#: spec hash names the result).
CODE_FILES = ("scripts/fingerspelling_v3r_grade.py", "scripts/render_pool.py", "scripts/render_avatar.py", "scripts/fingerspelling_render.py",
              "scripts/fingerspelling_render_transfer.py", "scripts/legacy_holistic_v3.py",
              "scripts/fingerspelling_landmarks_v3.py", "signtranslator/data_engineering/fingerspelling_features.py",
              "scripts/fingerspelling_l1_v3.py", "scripts/fingerspelling_l1_v2.py", "scripts/fingerspelling_l1.py",
              "signtranslator/models/fingerspelling_ctc.py", "signtranslator/avatar_render/retarget.py",
              "signtranslator/avatar_render/collision.py", "signtranslator/avatar_render/motion_filter.py",
              "reports/fingerspelling_selfie_camera.json", "reports/fingerspelling_v3r_grading_spec.json")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
#: Words: the confusable sets of the instrument (M/N, A/S/T/E, U/V/R, K/V, G/Q, H/U, P/K) and J/Z words.
WORDS = ("MAN", "NAME", "SEAT", "TASTE", "EAST", "RIVER", "SURE", "VERY", "KEVIN", "QUEEN", "GIG", "HUGH", "PACK",
         "PUNK", "JAZZ", "JOHN", "ZOE", "JUMP", "ZIP", "LIZZY", "BOB", "MARY", "TOM", "ALEX",
         # added with the D/E/O/R exclusion (before any authored read) so that graded words (none of D, E, O, R) cover
         # the kept confusable sets: M/N, A/S/T, U/V, K/V, H/U, G/Q, J/Z
         "SAM", "STAN", "MATT", "NINA", "IVAN", "KATY", "HULK", "QUIZ", "JILL", "LUCY", "PAUL", "ANITA",
         # added with GI-R2's final list (spec v3, before any authored read): words of graded letters only, so that
         # graded words keep covering A/S/T, H, N, V, Z, G after J, K, M, P, Q, U, X became NO GRADE
         "BILLY", "CHAN", "SALLY", "FAITH", "STACY", "LISA", "SHAWN", "ZACH", "WILLY", "VIC")
NEAR_MISS = (("M", "N"), ("A", "S"), ("A", "T"), ("A", "E"), ("S", "T"), ("S", "E"), ("T", "E"), ("U", "V"),
             ("U", "R"), ("V", "R"), ("K", "V"), ("G", "Q"), ("H", "U"), ("P", "K"))
FLIPS = (("H", "U"), ("U", "H"), ("P", "K"), ("K", "P"), ("G", "Q"), ("Q", "G"))   # (handshape of, orientation of)
#: EXCLUDED from graded verdicts (coordinator's decision after GI-R FAILED its gap bound, 2035c4b; fixed from GI-R
#: alone before any authored render is read): the render path itself loses these letters on real hands (E 9/18,
#: R 5/13 mostly to U, O 4/9, D 4/6). They get "NO GRADE (render path, GI-R)" and are report-only; so is every word
#: containing one, and every control whose verdict needs one of them read as itself. Controls that another pose must
#: NOT read as them stay graded.
EXCLUDED = "DEOR"
EXCLUDED_VERDICT = "NO GRADE (render path, GI-R)"
#: The final graded list (GI-R + GI-R2 rule, reports/fingerspelling_v3r_gaps.md), written by the GI-R2 read before any
#: authored read; every letter it leaves ungraded is report-only with its reason.
GRADED_FILE = ROOT / "reports" / "fingerspelling_v3r_graded_letters.json"


def ungraded_letters() -> dict:
    """letter -> reason, for every letter not graded (D, E, O, R always; GI-R2's insufficient-evidence letters)."""
    out = {c: EXCLUDED_VERDICT for c in EXCLUDED}
    if GRADED_FILE.exists():
        for c, v in json.loads(GRADED_FILE.read_text())["letters"].items():
            if not v["graded"]:
                out[c] = v["reason"]
    return dict(sorted(out.items()))
K_VARIANTS = 5
SEEDS = dict(dev=20261228, final=20261229)
#: Variant ranges (within the camera's calibration: distances 4.1-5.3 dm were rendered in calibration; offsets are a
#: few millimetres of a 5 cm face-to-hand span).
RANGES = dict(slot_scale=(0.9, 1.25), lead_seconds=(0.30, 0.50), camera_dx=(-0.06, 0.06), camera_dy=(-0.06, 0.06),
              camera_dz=(-0.2, 0.2))
#: Verdicts and bounds (pre-registered).
BOUNDS = dict(
    letter_correct_min=4,                 # of K_VARIANTS: the letter reads exactly (one letter, that letter)
    letter_max_empty=1,                   # more empty readings than this: the letter has NO GRADE (out of domain)
    max_silence_share=0.10,               # over every graded reading (letters + words): above it the grade is VOID
    near_miss_max_confusions=1,           # of K_VARIANTS: X's render read exactly as its near-miss Y
    flip_max_intended=1,                  # of K_VARIANTS: an orientation-flipped shape read as the handshape's letter
    frozen_max_motion_letter=1,           # of K_VARIANTS: frozen J/Z read as J/Z
    lead_only_min_silent=4,               # of K_VARIANTS: lead-in and return with the rest hand read nothing
    precision_min=0.80, precision_min_readings=5)


# ---- spec ------------------------------------------------------------------------------------------------------------

def variants(phase: str, n_items: int) -> list[list[dict]]:
    rng = np.random.default_rng(SEEDS[phase])
    out = []
    for _ in range(n_items):
        out.append([{k: round(float(rng.uniform(*r)), 4) for k, r in RANGES.items()} for _ in range(K_VARIANTS)])
    return out


def items() -> list[dict]:
    out = [dict(id=f"letter:{c}", kind="letter", text=c) for c in LETTERS]
    out += [dict(id=f"word:{w}", kind="word", text=w) for w in WORDS]
    out += [dict(id=f"flip:{a}-as-{b}", kind="flip", text=a, orientation_of=b) for a, b in FLIPS]
    out += [dict(id=f"frozen:{c}", kind="frozen", text=c) for c in "JZ"]
    out.append(dict(id="lead-only", kind="lead_only", text=""))
    return out


def make_spec(ungraded: dict | None = None) -> dict:
    """The grading spec; ``ungraded`` (letter -> reason) defaults to the current graded-letters file. v3-R is closed
    (not declarable): the committed spec v3 froze the 15-letter list GI-R2 gave, before the confirmatory read."""
    its = items()
    ung = ungraded_letters() if ungraded is None else dict(sorted(ungraded.items()))
    return dict(version="l1v3r-grading-spec-v3", items=its, excluded_letters="".join(ung), ungraded=ung,
                graded_letters="".join(c for c in LETTERS if c not in ung),
                graded_words=[w for w in WORDS if not set(w) & set(ung)], k_variants=K_VARIANTS, ranges=RANGES, bounds=BOUNDS,
                near_miss=NEAR_MISS, flips=FLIPS, seeds=SEEDS,
                variants={phase: dict(zip([i["id"] for i in its], variants(phase, len(its)))) for phase in SEEDS},
                verdicts=dict(
                    letter="READABLE if >= letter_correct_min of k readings are exactly that one letter; NO GRADE if "
                           "more than letter_max_empty readings are empty; otherwise NOT READABLE",
                    word="exact-match share over k and CER; corpus CER with a bootstrap over variants (2000 draws, "
                         "97.5% upper bound); empty readings counted as no-grade, not errors",
                    void="the whole grade is VOID when empty readings exceed max_silence_share of the graded letter "
                         "and word readings, or of all letter and word readings (out of the reader's domain)",
                    excluded="D, E, O, R: NO GRADE (render path, GI-R), report-only; words containing them are "
                             "report-only; near-miss X->Y is report-only when X is excluded (its render must read as "
                             "itself first); a kept letter's render read as an excluded letter on more than "
                             "near_miss_max_confusions of k is a graded failure; precision is graded over the kept "
                             "letters' items"))


def cmd_make_spec(args) -> int:
    Path(args.out).write_text(json.dumps(make_spec(), indent=1, sort_keys=True) + "\n")
    print(hashlib.sha256(Path(args.out).read_bytes()).hexdigest())
    return 0


# ---- pins ------------------------------------------------------------------------------------------------------------

def code_digest(root: Path = ROOT, files=CODE_FILES) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode() + b"\0" + (Path(root) / f).read_bytes() + b"\0")
    return h.hexdigest()


def render_pins(blender: Path) -> dict:
    """Blender version and EEVEE settings (the settings dict itself; render_avatar's settings hash also covers the
    whole code tree, which the code digest already pins)."""
    from render_avatar import RENDER_SETTINGS, blender_version
    return dict(blender_version=blender_version(blender),
                eevee_settings_sha256=hashlib.sha256(json.dumps(RENDER_SETTINGS, sort_keys=True).encode()).hexdigest())


def declared_rule(declared_sha: str, path: Path = RULE_FILE) -> dict:
    text = Path(path).read_text()
    if "Status: DECLARED" not in text:
        raise SystemExit("ALERT the v3-R rule is not declared: nothing is graded")
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if sha != declared_sha:
        raise SystemExit("ALERT the v3-R rule's SHA-256 differs from --declared-sha")
    m = re.search(r"Code digest:\s*`?([0-9a-f]{64})`?", text)
    if not m or m.group(1) != code_digest():
        raise SystemExit("ALERT the v3-R rule does not pin this code (Code digest mismatch)")
    pins = {}
    for key in ("blender_version", "eevee_settings_sha256", "camera_sha256"):
        mm = re.search(rf"{key}:\s*`([^`]+)`", text)
        if not mm:
            raise SystemExit(f"ALERT the v3-R rule does not pin {key}")
        pins[key] = mm.group(1)
    return dict(rule_sha256=sha, pins=pins)


def camera_sha256() -> str:
    return hashlib.sha256(json.dumps(json.loads(CAMERA_FILE.read_text())["camera"], sort_keys=True).encode()).hexdigest()


def check_selfie(bundle_camera: dict | None, extracted_size, camera: dict) -> None:
    """Refuse a render outside v3-R's scope: no selfie camera, a different camera, or another frame size."""
    if bundle_camera is None:
        raise SystemExit("ALERT not a selfie-camera render: v3-R grades selfie-framed renders only")
    if json.dumps(bundle_camera, sort_keys=True) != json.dumps(camera, sort_keys=True):
        raise SystemExit("ALERT the render's camera is not the pinned grading camera")
    if tuple(int(v) for v in extracted_size) != (camera["width"], camera["height"]):
        raise SystemExit(f"ALERT extracted frame size {tuple(extracted_size)} is not the camera's "
                         f"{camera['width']}x{camera['height']}")


# ---- states ----------------------------------------------------------------------------------------------------------

@contextmanager
def patched(fs, **values):
    old = {k: getattr(fs, k) for k in values}
    try:
        for k, v in values.items():
            setattr(fs, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(fs, k, v)


def item_state(item: dict, variant: dict):
    """The authored state of an item under a variant (timing scale, lead-in/return seconds)."""
    from signtranslator.generation import fingerspelling as fs
    from signtranslator.generation.vocabulary_expansion import LETTER_TIMING
    s = variant["slot_scale"]
    timing = dict(seconds={"normal": {n: v * s for n, v in LETTER_TIMING["seconds"]["normal"].items()},
                           "careful": dict(LETTER_TIMING["seconds"]["careful"])})
    lead = variant["lead_seconds"]
    with patched(fs, LEAD_SECONDS=lead, TRAIL_SECONDS=lead):
        if item["kind"] in ("letter", "word"):
            return fs.spell(item["text"], timing=timing).state
        if item["kind"] == "flip":
            letters = copy.deepcopy(fs.LETTERS)
            letters[item["text"]]["orientation"] = fs.LETTERS[item["orientation_of"]]["orientation"]
            with patched(fs, LETTERS=letters):
                return fs.spell(item["text"], timing=timing).state
        if item["kind"] == "frozen":
            letters = copy.deepcopy(fs.LETTERS)
            letters[item["text"]].pop("movement", None)                    # the handshape held, no stroke
            with patched(fs, LETTERS=letters):
                return fs.spell(item["text"], timing=timing).state
        if item["kind"] == "lead_only":
            tl = fs.timeline("B", timing=timing)
            from dataclasses import replace
            keys = [replace(k, pose=fs.rest_handshape()) for k in tl["keys"]]
            return fs.build_state(keys, [fs._rest_key("Left")] * len(keys), tl["times"], sample_id="lead-only")
    raise ValueError(item)


def variant_camera(camera: dict, variant: dict) -> dict:
    c = copy.deepcopy(camera)
    x, y, z = c["location_source"]
    c["location_source"] = [x + variant["camera_dx"], y + variant["camera_dy"], z + variant["camera_dz"]]
    c["variant"] = {k: variant[k] for k in ("camera_dx", "camera_dy", "camera_dz")}
    return c


# ---- verdicts --------------------------------------------------------------------------------------------------------

def letter_verdict(readings: list[str], letter: str, b: dict = BOUNDS) -> str:
    empty = sum(1 for r in readings if not r)
    if empty > b["letter_max_empty"]:
        return "NO GRADE"
    correct = sum(1 for r in readings if r == letter.lower())
    return "READABLE" if correct >= b["letter_correct_min"] else "NOT READABLE"


def word_stats(rows: dict, reps: int = 2000, seed: int = 0) -> dict:
    """rows: word -> list of k readings. Exact-match share and corpus CER (empty readings excluded as no-grade), with a
    bootstrap over variant indices."""
    from signtranslator.models.fingerspelling_ctc import edit_distance
    words = sorted(rows)
    k = max(len(v) for v in rows.values())
    err = np.full((len(words), k), np.nan)
    n = np.array([len(w) for w in words], dtype=float)
    exact = []
    for i, w in enumerate(words):
        for j, r in enumerate(rows[w]):
            if r:
                err[i, j] = edit_distance(w.lower(), r)
                exact.append(r == w.lower())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(reps, len(words)))
    picked = err[np.arange(len(words))[None, :], draws]
    ok = ~np.isnan(picked)
    cer = np.where(ok, picked, 0).sum(1) / np.maximum((ok * n[None, :]).sum(1), 1)
    graded = ~np.isnan(err)
    return dict(words=len(words), cer=float(np.nansum(err) / max((graded * n[:, None]).sum(), 1)),
                cer_hi=float(np.percentile(cer, 97.5)), exact_share=float(np.mean(exact)) if exact else None,
                empty_share=float(1 - graded.mean()))


def verdicts(readings: dict, spec: dict) -> dict:
    """readings: item id -> list of k letters-only readings. Every verdict of the spec, mechanically; excluded letters
    (spec["excluded_letters"]) are report-only."""
    b = spec["bounds"]
    ex = set(spec["excluded_letters"])
    its = {i["id"]: i for i in spec["items"]}
    letters = {i["text"]: readings[i["id"]] for i in its.values() if i["kind"] == "letter"}
    words = {i["text"]: readings[i["id"]] for i in its.values() if i["kind"] == "word"}
    kept = {c: v for c, v in letters.items() if c not in ex}
    graded_words = {w: v for w, v in words.items() if not set(w) & ex}
    other_words = {w: v for w, v in words.items() if set(w) & ex}
    silence_of = lambda groups: float(np.mean([not r for g in groups for v in g.values() for r in v]))  # noqa: E731
    silence = silence_of([kept, graded_words])
    silence_all = silence_of([letters, words])
    out = dict(silence_share=silence, silence_share_all_items=silence_all,
               void=max(silence, silence_all) > b["max_silence_share"])
    out["letters"] = {}
    for c, v in sorted(letters.items()):
        if c in ex:
            out["letters"][c] = dict(readings=v, verdict=spec.get("ungraded", {}).get(c, EXCLUDED_VERDICT), graded=False,
                                     report_only_verdict=letter_verdict(v, c, b))
        else:
            out["letters"][c] = dict(readings=v, verdict=letter_verdict(v, c, b), graded=True)
    out["words"] = dict(per_word={w: v for w, v in sorted(graded_words.items())}, **word_stats(graded_words))
    out["words_report_only"] = dict(per_word={w: v for w, v in sorted(other_words.items())}, **word_stats(other_words))
    nm = {}
    for x, y in spec["near_miss"]:
        for a, c in ((x, y), (y, x)):
            conf = sum(1 for r in letters[a] if r == c.lower())
            graded = a not in ex
            nm[f"{a}->{c}"] = dict(confusions=conf, graded=graded,
                                   passed=conf <= b["near_miss_max_confusions"] if graded else None)
    out["near_miss"] = nm
    out["excluded_false_alarms"] = {}
    for c, v in sorted(kept.items()):
        hits = sum(1 for r in v if r in {e.lower() for e in ex})
        out["excluded_false_alarms"][c] = dict(reads_as_excluded=hits, passed=hits <= b["near_miss_max_confusions"])
    out["flips"] = {}
    for i in its.values():
        if i["kind"] == "flip":
            # a flip tests that a pose must NOT read as the handshape's letter: graded whether or not that letter is
            hits = sum(1 for r in readings[i["id"]] if r == i["text"].lower())
            out["flips"][i["id"]] = dict(readings=readings[i["id"]], intended_reads=hits,
                                         passed=hits <= b["flip_max_intended"])
        if i["kind"] == "frozen":
            hits = sum(1 for r in readings[i["id"]] if i["text"].lower() in r)
            out.setdefault("frozen", {})[i["id"]] = dict(readings=readings[i["id"]], motion_letter_reads=hits,
                                                         passed=hits <= b["frozen_max_motion_letter"])
        if i["kind"] == "lead_only":
            silent = sum(1 for r in readings[i["id"]] if not r)
            out["lead_only"] = dict(readings=readings[i["id"]], silent=silent, passed=silent >= b["lead_only_min_silent"])

    def precision(items: dict) -> dict:
        emitted, correct = {}, {}
        for c0, v in items.items():
            for r in v:
                if len(r) == 1:
                    emitted[r] = emitted.get(r, 0) + 1
                    correct[r] = correct.get(r, 0) + (r == c0.lower())
        return {c: dict(readings=n, precision=correct[c] / n,
                        passed=n < b["precision_min_readings"] or correct[c] / n >= b["precision_min"])
                for c, n in sorted(emitted.items())}
    out["precision"] = {c: v for c, v in precision(kept).items() if c.upper() not in ex}   # graded
    out["precision_report_only_all_items"] = precision(letters)
    out["controls_passed"] = (all(v["passed"] for v in out["near_miss"].values() if v["graded"])
                              and all(v["passed"] for v in out["excluded_false_alarms"].values())
                              and all(v["passed"] for v in out["flips"].values())
                              and all(v["passed"] for v in out.get("frozen", {}).values())
                              and out.get("lead_only", {}).get("passed", False)
                              and all(v["passed"] for v in out["precision"].values()))
    graded_letters = [v for v in out["letters"].values() if v["graded"]]
    out["summary"] = dict(graded_letters=len(graded_letters), excluded=sorted(ex),
                          readable=sum(v["verdict"] == "READABLE" for v in graded_letters),
                          not_readable=sum(v["verdict"] == "NOT READABLE" for v in graded_letters),
                          no_grade=sum(v["verdict"] == "NO GRADE" for v in graded_letters),
                          graded_words=len(graded_words))
    return out


# ---- grade -----------------------------------------------------------------------------------------------------------

def load_reader(store):
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    blob = store.get(V3_CHECKPOINT_KEY)
    if hashlib.sha256(blob).hexdigest() != V3_CHECKPOINT_SHA256:
        raise SystemExit("ALERT the v3 checkpoint differs from its pin")
    ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval()
    model.load_state_dict(ck["model"])
    return model


def preflight(store, phase: str, declared_sha: str, blender: Path) -> dict:
    """Every pin, BEFORE the once-only marker and before any render: rule, code digest, camera, Blender and EEVEE
    settings, the reader, the spec."""
    from signtranslator.generation import fingerspelling as fs
    decl = declared_rule(declared_sha)
    if camera_sha256() != decl["pins"]["camera_sha256"]:
        raise SystemExit("ALERT the grading camera differs from its pin")
    rp = render_pins(blender)
    for k in ("blender_version", "eevee_settings_sha256"):
        if rp[k] != decl["pins"][k]:
            raise SystemExit(f"ALERT {k} differs from its pin ({rp[k]})")
    load_reader(store)
    spec = json.loads(SPEC_FILE.read_text())
    if phase not in spec["variants"]:
        raise SystemExit(f"ALERT no {phase} variants in the spec")
    alphabet = fs.spec_sha256()
    return dict(decl, spec=spec, alphabet_spec_sha256=alphabet,
                result_prefix=f"{RUN_PREFIX}/grades/{alphabet[:16]}/{phase}")


def render_job(item, variant, camera, out_dir: Path, blender: Path) -> dict:
    """The render job of one item under one variant (rendered by render_pool, any worker, any order)."""
    state = item_state(item, variant)
    return dict(state=state, camera=variant_camera(camera, variant), out_dir=str(out_dir), blender=str(blender),
                times=np.asarray(state.timestamps))


def read_render(out_dir: Path, expected_camera: dict, model) -> str:
    """The scope check, then frozen v3's letters-only reading of one rendered item."""
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    from signtranslator.data_engineering import fingerspelling_features as FF
    if (out_dir / "failed.txt").exists():
        raise SystemExit(f"ALERT render failed: {out_dir} ({(out_dir / 'failed.txt').read_text()[:200]})")
    bundle_camera = json.loads((out_dir / "camera.json").read_text())
    pose, left, right, w, h, t = T.hol_arrays(sorted((out_dir / "hol").glob("*.npz"))[0])
    check_selfie(bundle_camera, (w, h), expected_camera)
    x, _ = FF.features_v2(pose, left, right, w, h, float(1 / np.median(np.diff(t))), times=t, lowpass_hz=12.0)
    return L1.letters_only(V3.read_features(model, [x], "cpu")[0])


def cmd_preflight(args) -> int:
    import fingerspelling_l1 as L1
    p = preflight(L1.r2_store(), args.phase, args.declared_sha, Path(args.blender))
    print(json.dumps({k: p[k] for k in ("rule_sha256", "alphabet_spec_sha256", "result_prefix")}))
    return 0


def cmd_grade(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    store = L1.r2_store()
    pre = preflight(store, args.phase, args.declared_sha, Path(args.blender))   # all pins BEFORE the marker
    prefix = pre["result_prefix"]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if args.phase == "final":
        T.once_marker(store, f"{prefix}/started.json", dict(rule_sha256=pre["rule_sha256"], code_digest=code_digest(),
                                                            alphabet_spec_sha256=pre["alphabet_spec_sha256"]))
    spec = pre["spec"]
    camera = json.loads(CAMERA_FILE.read_text())["camera"]
    import render_pool
    plan = []
    for item in spec["items"]:
        for k, variant in enumerate(spec["variants"][args.phase][item["id"]]):
            d = Path(args.work_dir) / args.phase / stamp / f"{item['id'].replace(':', '_')}-{k}"
            plan.append((item, variant, d))
    results = render_pool.run([render_job(item, v, camera, d, Path(args.blender)) for item, v, d in plan],
                              args.workers, log=T.log)
    model = load_reader(store)
    readings = {}
    for item, variant, d in plan:                       # read in the spec's order, whatever order renders finished in
        readings.setdefault(item["id"], []).append(read_render(d, variant_camera(camera, variant), model))
    result = dict(phase=args.phase, rule_sha256=pre["rule_sha256"], code_digest=code_digest(),
                  render_memory=render_pool.memory_summary(results),
                  alphabet_spec_sha256=pre["alphabet_spec_sha256"], spec_sha256=hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest(),
                  readings=readings, verdicts=verdicts(readings, spec), utc=stamp)
    key = f"{prefix}/result.json" if args.phase == "final" else f"{prefix}/{stamp}/result.json"
    L1.put_or_fail(store, key, json.dumps(result, indent=1, sort_keys=True, default=float).encode())
    print(json.dumps(dict(key=key, void=result["verdicts"]["void"], summary=result["verdicts"]["summary"],
                          controls_passed=result["verdicts"]["controls_passed"])))
    return 0


def cmd_code_digest(args) -> int:
    print(code_digest())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("make-spec")
    c.add_argument("--out", default=str(SPEC_FILE))
    c.set_defaults(func=cmd_make_spec)
    c = sub.add_parser("code-digest")
    c.set_defaults(func=cmd_code_digest)
    for name, fn in (("preflight", cmd_preflight), ("grade", cmd_grade)):
        c = sub.add_parser(name)
        c.add_argument("--phase", choices=("dev", "final"), required=True)
        c.add_argument("--declared-sha", required=True)
        c.add_argument("--work-dir")
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.add_argument("--workers", type=int, default=4)
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
