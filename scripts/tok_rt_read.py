"""Tokenizer round-trip read: at the deployable predicted timing, how much does d2's round trip cost real monocular signing and stitched real words on v1? Is the loss in the codebook or in the autoencoder? Is it v1-specific? Eval only: nothing trains, nothing here moves M1, and no outcome is a system score or a selection input.

**The rule is ``reports/tok_rt_rule.md``.** A declared read refuses to start unless that file exists, does not read as a draft in its first 4,000 bytes, and its SHA-256 is the one the job is given (``TOK_DECLARED``). The measures, the gates and the outcomes are fixed there; this code computes them (``primary``, ``outcome``) and changes none of them. The design is ``reports/phase3_coverage_and_tokenizer.md`` section 2.3.

**Forms** (D20's 500 clips; nearest-valid fill everywhere; d2 step 5000; no gains):
- real monocular: ``nearest_monocular`` (R1, true length, an anchor) and ``round_trip_monocular`` (R2, true length, ``path_read``'s own builder); ``nearest_monocular_predicted`` (R3: R1 time-scaled to the clip's predicted frames, ``compositional.time_scale``), ``rt_nearest_monocular_predicted`` (R4: R3 through d2) and ``noquant_nearest_monocular_predicted`` (R5: R3 through d2 without the quantiser);
- stitched real words, draws 1-4 of ``parent_controls``' oracle (its words, its picks by ``pick_index``, its cut, plan and stitch): ``d<k>_oracle_nearest_predicted`` (O1: each picked clip nearest-filled, no round trip), ``d<k>_oracle_rt_nearest_predicted`` (O2: O1's clips through d2, then the same cut and stitch), ``d<k>_oracle_noquant_predicted`` (O3), ``d<k>_oracle_stored`` (O4: the stored oracle states, neutral-fill input and d2, read again as a control), and O1, O2 at true length (``d<k>_oracle_nearest_true``, ``d<k>_oracle_rt_nearest_true``, report only);
- the official composition: ``official_predicted`` (C1: a10's ``core_crossfade@predicted`` rebuilt from the W14b cache ``d316d544`` by ``w5/variant_motion.py``'s own path) and ``official_predicted_recon`` (C2: C1 re-encoded and decoded by d2: the idempotence control);
- ``blank_predicted`` (the blank held for the clip's predicted frames, a10's ``blank@predicted``), and W3's seven anchors (``w3_read.ANCHORS``).

**Builds** (``build``, before any instrument; states on the pod's disk only, never uploaded; an index of hashes, rows and controls is):
- ``--part monocular``: R3-R5; on a declared read each clip's predicted frames must equal the stored a10 shard's ``frames_blank_predicted``;
- ``--part official``: C1 and C2; every non-empty clip's planned frames and wrist speed must equal the stored a10 shard's, exactly, as ``w5/variant_motion.py`` checks;
- ``--part oracle --draw K``: O1-O3, O5, O6, and O4 rebuilt with the stored recipe. The rebuilt rows (each word's pick, corpus and cut window, the dropped words, the emptiness, the frames) must equal the stored composed index's rows exactly, and the rebuilt O4 state must have the stored state's clock and marks (timestamps, channels, validity) on every non-empty clip. A miss exits 3 and voids the whole read (``void/build-...``): the new forms would not stand on the stored ones. The rebuilt O4 values are compared with the stored ones (bytes; the largest value difference) and **reported, not gated**: d2's codes can flip between devices (a CPU rebuild of draw 2's first five clips, whose rows, clocks and marks matched exactly and whose loader equals ``round_tripper``'s to 0.0, differed from the CUDA-built stored states by 0.17 to 0.99), so the stored O4 states themselves are what each instrument reads and must reproduce. Fewer than all non-empty clips byte-identical prints a non-gating ALERT, carried into the verdict's notes.

**Controls, per instrument, before any new form is read** (``control``; a miss voids that instrument's read, status 3):
- every instrument: W3's anchor controls, unchanged (``w3_read.control_rows``);
- v1: also ``round_trip_monocular`` against the path read's stored form (``0ce7d0d7``), ``blank_predicted`` and ``official_predicted`` against the stored a10 report (``85388696``: at least 0.98 of hypotheses identical, BLEU within 0.05, own-reference NLL within 0.001), and ``d1..d4_oracle_stored`` against parent-controls' stored v1 forms;
- parent: ``d1..d4_oracle_stored`` against parent-controls' stored parent forms;
- mirror: ``d1..d3_oracle_stored`` against parent-controls' stored mirror forms (draw 4 has none: read, not compared).

**Order and voids.** v1 reads first and decides. A void v1 decides nothing. The parent decides condition 4 (its ΔO direction) and nothing else: a void, failed or alerted parent leaves v1's outcome, but condition 4 cannot be met. Only the mirror is report only.

**Smoke** (``--smoke-train 5``): references and real monocular from 5 c02 train clips; the oracle and the official composition from the first 5 D20 sentences' stored words (no D20 clip or reference is read), as ``parent_controls``' smoke composed. Every build control runs in the smoke against the stored rows of those 5 sentences. The instrument controls compare nothing in a smoke, and say so.

Nothing reads C20, the reserve or How2Sign test: the list is ``s2_lib``'s D20 (or a smoke's c02 train clips), and ``path_read``'s lookup refuses c00 and any other partition. ASL Citizen and STEM Wiki are not read: the oracle's word records are refused outside the three corpora (``parent_controls.check_word_record``).

    python scripts/tok_rt_read.py stored-check
    python scripts/tok_rt_read.py inputs --expect-gpu NVIDIA_L40S --model-file W/model.json
    python scripts/tok_rt_read.py preflight --final-key K --void-prefix V --prefix D --out-dir W/out/d20 --declared-sha SHA [--rerun-cause TEXT]
    python scripts/tok_rt_read.py build --part oracle --draw 1 --model-file W/model.json --built W/built --summary-file W/out/build-oracle-1.json --void-prefix V
    python scripts/tok_rt_read.py read --instrument v1 --forms control --built W/built --out-dir W/v1
    python scripts/tok_rt_read.py control --instrument v1 --out-dir W/v1 --void-prefix V
    python scripts/tok_rt_read.py read --instrument v1 --forms new --built W/built --out-dir W/v1 --resume
    python scripts/tok_rt_read.py merge --instrument v1 --out-dir W/v1 --output-file W/report-v1.json
    python scripts/tok_rt_read.py verdict --reports W/report-v1.json W/report-parent.json W/report-mirror.json --builds W/build/*.json --output-file W/verdict.json

The job is ``runpod/fleet/tok_rt_read.sh``.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "w5")]

import parent_comp as C  # noqa: E402
import parent_controls as PC  # noqa: E402
import path_read as R  # noqa: E402
import s2_lib as L  # noqa: E402
import symmetric_ft as SYM  # noqa: E402
import tok_probes as P  # noqa: E402
import tok_v1 as T  # noqa: E402
import variant_motion as VM  # noqa: E402
import w3_read as W  # noqa: E402
from signtranslator.eval import provenance, s0_metrics as M  # noqa: E402

PROBE = "tok-rt-read"
JOB_FILE = "runpod/fleet/tok_rt_read.sh"
EXTRA_FILES = (JOB_FILE, "scripts/w5/variant_motion.py", "reports/tok_rt_rule.md")      # in the code digest beside scripts/*.py and signtranslator/
PREFIX = f"{L.O}/round20/tok-rt-read"
RULE = ROOT / "reports" / "tok_rt_rule.md"
FPS = R.FPS
INSTRUMENT_NAMES = W.INSTRUMENT_NAMES
DRAWS = (1, 2, 3, 4)
COMPOSED = f"{PC.PREFIX}/composed"
ANCHORS = W.ANCHORS
EXTRA_CONTROL = ("round_trip_monocular", "blank_predicted", "official_predicted")
ORACLE_KINDS = dict(nearest_predicted=("nearest", "predicted"), rt_nearest_predicted=("rt_nearest", "predicted"), noquant_predicted=("noquant", "predicted"),
                    nearest_true=("nearest", "true"), rt_nearest_true=("rt_nearest", "true"))
FILLS = ("nearest", "rt_nearest", "noquant")
MONO_NEW = ("nearest_monocular_predicted", "rt_nearest_monocular_predicted", "noquant_nearest_monocular_predicted")
OFFICIAL_NEW = ("official_predicted_recon",)


def oracle_form(k: int, kind: str) -> str:
    return f"d{k}_oracle_{kind}"


ORACLE_STORED_FORMS = tuple(oracle_form(k, "stored") for k in DRAWS)
CONTROL_FORMS = ANCHORS + EXTRA_CONTROL + ORACLE_STORED_FORMS
NEW_FORMS = MONO_NEW + OFFICIAL_NEW + tuple(oracle_form(k, kind) for k in DRAWS for kind in ORACLE_KINDS)
FORMS = CONTROL_FORMS + NEW_FORMS
PARTS = ("monocular", "official", "oracle")

# ---- pins: every stored object this read compares with, by key and full SHA-256 -------------------------------------------
A10_REPORT = (f"{L.O}/round20/phase-a/a10-predicted-gains-r10.json", "85388696bdcb45502ef8628d2a55b8f0d8637b7ebcdda310a9c2f574f3d2f550")
A10_SHARD = (VM.STORED, VM.STOREDSHA)
A4_REPORT = (f"{L.O}/round20/phase-a/a4-w14b-n16-r10.json", "25bff85153d8a3dd8ad2a7205a586d526621bb17a124ea420e086012c9217e4f")
PREDICTED = C.PREDICTED                       # core_crossfade@predicted
BLANK_PREDICTED = f"blank{PREDICTED[len('core_crossfade'):]}"      # blank@predicted
PATH_READ = f"{L.O}/round20/path-read/forms"
PATH_READ_FORMS = dict(blank=(f"{PATH_READ}/form-blank.json", "853dc56c3dad162ec64bda197541a9cc5dcb4beb719c101b52dede6345de1e2a"),
                       nearest_monocular=(f"{PATH_READ}/form-nearest_monocular.json", "2b8683a88699ff20825a6ed9a63056c12246938bf3a93d079597c9eabd7363b3"),
                       round_trip_monocular=(f"{PATH_READ}/form-round_trip_monocular.json", "0ce7d0d7a25ee8c8d35894b372bd724c378cfaba6ed551af65069de544edcacd"))
ORACLE_STORED = {
    "v1": {1: "e2fdde6e1afc98e90fea15a59f9e61087964ea12cb96ac4f5772d67103de7ace", 2: "c32f14bb893d6b5c5cf8a57118c1861d3230c78496a32c7bc90afa4cef7c0f54",
           3: "8fd2d371e94834484a6ae5c328ab0e4662e90f0731afb6435ece5860c88203aa", 4: "c719f39c560fac940f752d69d1447613a8857fb331a67f2586b1b02a25ddaa8b"},
    "parent": {1: "08c472a17c3f47272b670ef55d797d623b02d729f8a9fe34f8c88c4e893b72ab", 2: "69d8d554f84ac8f37c8d1209e73a659fb76b3cf4cf2ff1c944db47e4c1bb6f60",
               3: "fc18f5213c2d61560a07479b68f223e58672ed04afbbc0ed319bf26579b0d275", 4: "8168f14c02e2f2c10bb838c84ce0f4a795e661741953871b3187c962efbc5a4f"},
    "mirror": {1: "0e7da24dd152838d648811d1fbd2b3659add7b73c416e13f242ac38b199dacb9", 2: "46ef55e78a4a49f7f00277284dcae6736345f4c7ec4f7f544097814e2fd5f976",
               3: "023184cf45620344f59e139ca3b8eb811182fcf0ce1c7358802ba5d91f04b912"}}
ORACLE_FOLDER = dict(v1="forms-v1", parent="forms", mirror="forms-mirror")
ORACLE_DIGEST = dict(v1="9eab6e04d0a92ca0e5d8dddca9fc550d06f8a7f06e6d03d4fdc3589eeeca01f3", parent=PC.COMPOSED_DIGEST, mirror=PC.COMPOSED_DIGEST)
# the stored figures each pinned object must reproduce (computed from the stored objects 2026-12-20; BLEU to 3 places)
STORED_BLEU = dict(path_blank=1.68, nearest_monocular=2.653, round_trip_monocular=2.391, official_predicted=1.985, blank_predicted=1.559,
                   oracle=dict(v1={1: 1.951, 2: 2.383, 3: 2.05, 4: 2.195}, parent={1: 2.977, 2: 4.121, 3: 3.544, 4: 3.593}, mirror={1: 3.505, 2: 3.68, 3: 3.626}))
STORED_TRUE_LENGTH_RT_NATS = -0.0168          # reports/phase3_coverage_and_tokenizer.md 2.2: R2 - R1 on v1, to 4 places
BOOT = 2000
T_975_DF3 = 3.182446305284263                 # scipy.stats.t.ppf(0.975, 3): the t interval over four draws
SHARED_FLOOR = 475
# the declared gates (reports/tok_rt_rule.md), in nats of likelihood and points of BLEU; a difference is (first form) - (second form)
GATES = dict(oracle_nats=-.020, mono_nats=-.015, oracle_bleu=-.30, closed_nats=-.010, closed_bleu=-.15, recon_share=.5, codebook_q=.5, autoencoder_q=.25)
NOT_DECIDED = "eval only: the outcome is the declared rule's, computed here; it is not a system score, an M1 read or a selection input, and nothing trains"


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    try:
        return provenance.code_digest(extra_files=EXTRA_FILES)
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def rule_sha256() -> str:
    """The rule file's SHA-256 as it stands: written into every form, build index, control, report and verdict."""
    try:
        return hashlib.sha256(RULE.read_bytes()).hexdigest()
    except OSError as error:
        raise SystemExit(f"no rule file ({error}): a read that cannot name its rule is void")


# ---- the declared rule -------------------------------------------------------------------------------------------------------

def check_declared(sha: str | None, *, rule: Path = RULE) -> str:
    """The declared rule's hash, or refuse: the file must exist, must not read as a draft in its first 4,000 bytes, and must be exactly ``sha``."""
    if not sha:
        raise SystemExit("no declared rule: set TOK_DECLARED to the SHA-256 of reports/tok_rt_rule.md")
    if not rule.exists():
        raise SystemExit(f"{rule} does not exist: the rule is not declared")
    raw = rule.read_bytes()
    if b"DRAFT" in raw.upper()[:4000]:
        raise SystemExit(f"{rule} still reads as a draft")
    if b"NOT YET DECLARED" in raw.upper()[:4000]:
        raise SystemExit(f"{rule} says it is not yet declared")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != sha:
        raise SystemExit(f"{rule} has SHA-256 {digest}, not the declared {sha}")
    return digest


# ---- pinned stored objects ---------------------------------------------------------------------------------------------------

def pinned_json(store, key: str, sha: str) -> dict:
    raw = store.get(key)
    P.check_sha(raw, sha, key)
    return json.loads(raw)


def oracle_stored_key(instrument: str, k: int) -> str:
    return f"{PC.PREFIX}/{ORACLE_FOLDER[instrument]}/form-d{k}_oracle.json"


def load_oracle_stored(store, instrument: str, k: int) -> dict:
    """parent-controls' stored read of draw k's oracle through ``instrument``, by its full hash, of its digest and instrument."""
    sha = ORACLE_STORED[instrument].get(k)
    if sha is None:
        raise SystemExit(f"{instrument} has no stored oracle read of draw {k}")
    key = oracle_stored_key(instrument, k)
    read = pinned_json(store, key, sha)
    if read.get("form") != f"d{k}_oracle" or read.get("declared_read") is not True or read.get("code_digest") != ORACLE_DIGEST[instrument] \
            or read.get("instrument", {}).get("sha256") != PC.INSTRUMENTS[instrument]["sha256"]:
        raise SystemExit(f"{key}: not parent-controls' stored {instrument} read of draw {k}'s oracle")
    return read


def load_path_read(store, name: str) -> dict:
    key, sha = PATH_READ_FORMS[name]
    read = pinned_json(store, key, sha)
    if read.get("form") != name or read.get("declared_read") is not True or read.get("instrument", {}).get("sha256") != L.TRANSLATOR_SHA:
        raise SystemExit(f"{key}: not the path read's stored {name}")
    return read


def load_a10(store) -> dict:
    report = pinned_json(store, *A10_REPORT)
    if report.get("settings", {}).get("translator_key") != PC.INSTRUMENTS["v1"]["checkpoint_key"] or report["settings"].get("core_margin") != .1 \
            or report["settings"].get("model_sha256") != C.MODEL_SHA or (report["settings"].get("round20") or {}).get("word_cache", {}).get("sha256") != VM.CACHESHA:
        raise SystemExit(f"{A10_REPORT[0]}: not a10's official arm read by v1")
    return report


def load_shard(store) -> dict:
    shard = pinned_json(store, *A10_SHARD)
    return {c["sign"]: c for c in shard["clips"]}


def corpus_bleu(hypotheses, references) -> float:
    """Corpus BLEU (0-100), unrounded: ``s0_metrics.bleu_ci_fast``'s point before its rounding to 3 places."""
    return float(M.bleu_from_statistics(M.bleu_statistics(hypotheses, references).sum(0)))


def stored_bleu(read: dict) -> float:
    return corpus_bleu(read["hypotheses"], read["references"])


def check_figure(what: str, got: float, want: float) -> None:
    if abs(got - want) > 5e-4:
        raise SystemExit(f"{what}: BLEU {got}, not the pinned {want}")


def pin_check(store, *, figures: bool) -> dict:
    """Every pinned stored object, by hash; with ``figures``, each one's BLEU against the pinned figure. No instrument, no state."""
    records, declared, _ = L.open_read_list(store, 0)
    P.check_read_list(records, declared)
    signs, texts = [r["sign"] for r in records], [r["text"] for r in records]
    out = dict(path_read={}, oracle={}, composed={})
    for name in PATH_READ_FORMS:
        read = load_path_read(store, name)
        if read["signs"] != signs or read["references"] != texts:
            raise SystemExit(f"the path read's {name} holds other clips than D20, or another order")
        out["path_read"][name] = stored_bleu(read)
    a10 = load_a10(store)
    if a10["signs"] != signs or a10["references"] != texts:
        raise SystemExit("a10 holds other clips than D20, or another order")
    out["a10"] = {f: M.bleu_ci_fast(a10["forms"][f]["hypotheses"], texts)[0] for f in (PREDICTED, BLANK_PREDICTED)}
    shard = load_shard(store)
    if sorted(shard) != sorted(signs):
        raise SystemExit("the a10 shard holds other clips than D20")
    P.check_sha(store.get(A4_REPORT[0]), A4_REPORT[1], A4_REPORT[0])
    P.check_sha(store.get(VM.CACHE), VM.CACHESHA, VM.CACHE)
    for k in DRAWS:
        index = PC.load_index(store, COMPOSED, k, "v1")
        out["composed"][k] = PC.COMPOSED_INDEX[k][:8]
        if [r["sign"] for r in sorted(index["rows"]["oracle"], key=lambda r: r["clip"])] != signs:
            raise SystemExit(f"draw {k}: the composed oracle rows are not D20's clips in order")
    for instrument, draws in ORACLE_STORED.items():
        out["oracle"][instrument] = {}
        for k in draws:
            read = load_oracle_stored(store, instrument, k)
            if read["signs"] != signs or read["references"] != texts:
                raise SystemExit(f"{instrument}'s stored oracle of draw {k} holds other clips than D20, or another order")
            out["oracle"][instrument][k] = stored_bleu(read)
    if figures:
        check_figure("path read blank", out["path_read"]["blank"], STORED_BLEU["path_blank"])
        for name in ("nearest_monocular", "round_trip_monocular"):
            check_figure(f"path read {name}", out["path_read"][name], STORED_BLEU[name])
        check_figure("a10 official", out["a10"][PREDICTED], STORED_BLEU["official_predicted"])
        check_figure("a10 blank@predicted", out["a10"][BLANK_PREDICTED], STORED_BLEU["blank_predicted"])
        for instrument, draws in STORED_BLEU["oracle"].items():
            for k, want in draws.items():
                check_figure(f"{instrument} stored oracle draw {k}", out["oracle"][instrument][k], want)
        blank, near, trip = (np.asarray(load_path_read(store, n)["nll"])[:, 0] for n in ("blank", "nearest_monocular", "round_trip_monocular"))
        out["true_length_round_trip_nats"] = round(float((near - trip).mean()), 5)
        if abs(out["true_length_round_trip_nats"] - STORED_TRUE_LENGTH_RT_NATS) > 5e-5:
            raise SystemExit(f"R2 - R1 is {out['true_length_round_trip_nats']} nats, not the report's {STORED_TRUE_LENGTH_RT_NATS}")
        out["a4_core_crossfade_bleu"] = json.loads(store.get(A4_REPORT[0]))["forms"]["core_crossfade"]["bleu"]
    return out


def run_stored_check(args) -> int:
    """Local and read-only: every pin and every stored figure; prints them. No instrument, no state, no write."""
    from train_text_to_motion import make_store
    P.check_pins()
    print(json.dumps(dict(stored_check=pin_check(make_store(args.store), figures=True)), default=str), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type the stored forms were read on, every pin, and the stage-2 model fitted once to a file."""
    import round15_stage2_fit as fit
    from train_text_to_motion import make_store
    P.check_pins()
    PC.check_gpu(args.expect_gpu)
    store = make_store(args.store)
    pins = pin_check(store, figures=False)
    path = Path(args.model_file)
    if not path.exists():
        model, _ = fit.fit_model(fit.agc._store(args.store), L.EVAL_MIX, L.EVAL_MIX_SHA)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(model))
    model = PC.load_model(path)
    if model["sha256"] != VM.MODEL:
        raise SystemExit(f"the stage-2 model is {model['sha256']}, not a10's {VM.MODEL}")
    print(json.dumps(dict(inputs="clear", gpu=P.environment().get("gpu"), code_digest=code_digest(), model=model["sha256"][:8], composed=pins["composed"])), flush=True)
    return 0


# ---- predicted timing --------------------------------------------------------------------------------------------------------

def duration_pin() -> dict:
    from round15_compose_eval import parse_duration_pin
    intercept, slope, _ = parse_duration_pin(C.DURATION)
    return dict(intercept=intercept, slope=slope)


def predicted_frames(texts) -> list[int]:
    """Each sentence's predicted frames, ``round15_compose_eval``'s blank@predicted length: max(1, round(predicted seconds x 24))."""
    from signtranslator.generation.composition_v2 import predicted_seconds
    pin = duration_pin()
    return [max(1, int(round(predicted_seconds(pin, t) * FPS))) for t in texts]


def at_frames(state, frames: int):
    """``state`` time-scaled to exactly ``frames`` frames at 24 fps (``compositional.time_scale``: first and last frames kept)."""
    from signtranslator.generation.compositional import time_scale
    out = time_scale(state, frames)
    if len(out.timestamps) != frames:
        raise SystemExit(f"time_scale gave {len(out.timestamps)} frames, not {frames}")
    return out


def fill_clip(fill: str, state, tokenizer):
    """A word clip or a real clip under one of the read's fills: nearest-valid fill, then d2's round trip or d2 without its quantiser on the filled clip."""
    filled = T.cap_form("v0_nearest_fill", state, tokenizer)
    if fill == "nearest":
        return filled
    if fill == "rt_nearest":
        return P.decoded_form("round_trip", filled, tokenizer, None)
    if fill == "noquant":
        return P.decoded_form("no_quant", filled, tokenizer, None)
    raise SystemExit(f"unknown fill {fill}")


def monocular_forms(r1, frames: int, tokenizer) -> dict:
    """R3, R4, R5 of one clip from its nearest-filled monocular state R1. R3 is every-frame valid on the read channels, so it goes through d2 as it stands."""
    r3 = at_frames(r1, frames)
    return dict(nearest_monocular_predicted=r3, rt_nearest_monocular_predicted=P.decoded_form("round_trip", r3, tokenizer, None),
                noquant_nearest_monocular_predicted=P.decoded_form("no_quant", r3, tokenizer, None))


# ---- builds (local states; an index of hashes, rows and controls) ----------------------------------------------------------

def save_state(state, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()                         # a resumed build rewrites its own local scratch
    return state.save(path)


def tag(sign: str) -> str:
    return hashlib.sha256(sign.encode()).hexdigest()[:20]


def void_marker(store, void_prefix: str | None, name: str, result: dict) -> None:
    if not void_prefix or store is None:
        return
    key = f"{void_prefix.rstrip('/')}/{name}-{code_digest()}.json"
    if not store.exists(key):
        store.put(key, json.dumps(dict(kind=f"{PROBE}-void", name=name, code_digest=code_digest(), environment=P.environment(), result=result), indent=1, sort_keys=True, default=str).encode())


def finish_build(store, args, part: str, index: dict, misses: list[str]) -> int:
    """Write the build's index (local, beside its states) and the same index as its summary (for upload: hashes, rows and controls, no state), then exit 3 on any control miss, after its void marker on a declared read."""
    built = Path(args.built) / part_dir(part, args.draw)
    index = dict(index, misses=misses, reproduced=not misses, code_digest=code_digest(), rule_sha256=rule_sha256(), environment=P.environment())
    index.setdefault("notes", [])
    P.write_report_once(built / "index.json", index)
    P.write_report_once(Path(args.summary_file), index)
    print(json.dumps(dict(build=part_dir(part, args.draw), clips=len(index.get("rows", [])), misses=len(misses), notes=len(index["notes"]), reproduced=not misses)), flush=True)      # counts only: misses and notes stay in the index
    if not misses:
        return 0
    if index["declared_read"]:
        void_marker(store, args.void_prefix, f"build-{part_dir(part, args.draw).replace('/', '-')}", dict(misses=misses))
    print(f"ALERT the {part_dir(part, args.draw)} build does not reproduce its stored rows ({len(misses)} misses, in its index). The read is void: nothing is read, no retry", flush=True)
    return 3


def part_dir(part: str, draw: int | None) -> str:
    return f"oracle/draw{draw}" if part == "oracle" else part


def predicted_frame_misses(records, frames: list[int], shard: dict) -> list[str]:
    """Each clip whose predicted frames are not the stored a10 shard's ``frames_blank_predicted``: a build miss."""
    return [f"{r['sign']} predicted frames {f} against a10's {shard[r['sign']]['frames_blank_predicted']}" for r, f in zip(records, frames) if shard[r["sign"]]["frames_blank_predicted"] != f]


def build_monocular(store, args) -> int:
    records, declared, described = L.open_read_list(store, args.smoke_train)
    R.check_lookup_records(records, declared)
    refs = L.load_states(store, records)
    clips, lost, _ = R.open_monocular(store, records, refs, declared)
    if declared and lost:
        raise SystemExit(f"{len(lost)} D20 clips have no monocular state: every form reads every clip")
    tokenizer = L.load_tokenizer(store)
    frames = predicted_frames([r["text"] for r in records])
    misses = predicted_frame_misses(records, frames, load_shard(store)) if declared else []
    out = Path(args.built) / "monocular"
    rows = []
    for c in clips:
        r1 = T.cap_form("v0_nearest_fill", c.conformed, tokenizer)
        made = monocular_forms(r1, frames[c.index], tokenizer)
        rows.append(dict(sign=c.sign, index=c.index, frames=frames[c.index], states={n: save_state(s, out / n / f"{tag(c.sign)}.npz") for n, s in made.items()}))
    return finish_build(store, args, "monocular", dict(kind=f"{PROBE}-build-monocular", declared_read=declared, list=described, lost=lost, rows=rows), misses)


def official_misses(sign: str, stored: dict, frames: int, made: dict | None) -> list[str]:
    """One clip of C1 against the stored a10 shard's clip: the predicted frames; no words here and none planned there; else the state's frames, the plan's and a10's
    planned frames all equal, and the wrist speed exactly a10's. ``made``: None for a clip with no words, else dict(state_frames, plan_frames, wrist)."""
    misses = []
    if frames != stored["frames_blank_predicted"]:
        misses.append(f"{sign} predicted frames {frames} against a10's {stored['frames_blank_predicted']}")
    planned = (stored["plans"].get(VM.FORM) or {}).get("predicted")
    if made is None:
        if planned is not None:
            misses.append(f"{sign}: no words here, a planned composition in a10")
        return misses
    want = (planned or {}).get("frames")
    if made["state_frames"] != made["plan_frames"] or made["plan_frames"] != want:
        misses.append(f"{sign}: {made['state_frames']} frames, plan {made['plan_frames']}, a10 {want}")
    if made["wrist"] != stored["motion"][PREDICTED]["wrist_speed"]:
        misses.append(f"{sign}: wrist speed {made['wrist']} against a10's {stored['motion'][PREDICTED]['wrist_speed']}")
    return misses


def official_rows(store, records, declared: bool, model_file: str, clips: int) -> tuple[list[dict], list[str]]:
    """C1 and C2 of the first ``clips`` D20 sentences (all 500 on a declared read), with ``w5/variant_motion.py``'s own path for the official arm, and its checks against the stored a10 shard: planned frames and wrist speed exactly, every non-empty clip."""
    import tempfile
    from functools import partial
    import round15_compose_eval as ce
    import round15_stage2 as r2
    import round15_stage2_fit as fit
    from compositional_baseline import motion_rows, shuffle_order
    from evaluate_text_to_motion import load_state
    from round20_lib import cached_material
    from sentence_exposure_diagnostic import derangement
    from signtranslator.generation.composition_v2 import predicted_seconds
    from signtranslator.generation.compositional import CORE_RULE, crossfade_frames, isolated_corpora, training_vocabulary
    with tempfile.TemporaryDirectory() as tmp:
        arm = VM.parsed("official", Path(tmp))
    if arm.timing != "sign-fitted" or arm.retime != "reference" or not arm.predicted_duration or arm.core_margin != .1 or arm.core_squeeze_cap is not None:
        raise SystemExit("a10's official arm did not parse as declared")
    manifest = L.load_manifest_at(store, L.EVAL_MIX, L.EVAL_MIX_SHA)
    d20 = L.load_read_list(store, manifest)
    if declared and [r["sign"] for r in d20] != [r["sign"] for r in records]:
        raise SystemExit("the D20 list differs from the read list")
    corpora = isolated_corpora(manifest)
    vocab = training_vocabulary(manifest, corpora)
    model = PC.load_model(model_file)
    fractions = fit.sign_fractions(manifest, vocab)
    del manifest
    cache = {r["entry"]: r for r in pinned_json(store, VM.CACHE, VM.CACHESHA)["entries"]}
    shard = load_shard(store)
    tokenizer = L.load_tokenizer(store)
    texts = [r["text"] for r in d20]
    details, words = ce.stage1_selection(texts, vocab)
    plans = [r2.plan_words(w, model, vocab, rows=d) for w, d in zip(words, details)]
    orders = [shuffle_order(len(p["entries"]), i, 0) for i, p in enumerate(plans)]
    jobs = r2.plan_jobs([VM.FORM], plans, derangement(len(texts), 1), orders, seconds=None, vocab=vocab, timing="sign-fitted", overlap=crossfade_frames(.15))
    cores = partial(r2.sign_core, fractions=fractions, margin=arm.core_margin, tighten=arm.tighten_cores)
    pin, states, rows, misses = duration_pin(), {}, [], []
    for i in range(clips):
        sign, job = d20[i]["sign"], jobs[(VM.FORM, "", i)]
        stored = shard[sign]
        frames = max(1, int(round(predicted_seconds(pin, texts[i]) * FPS)))
        if job is None:
            misses += official_misses(sign, stored, frames, None)
            rows.append(dict(clip=i, sign=sign, empty=True, frames=frames))
            continue
        for w in job["words"]:
            if w not in states:
                pick = cache[w]["chosen"]["16"]
                states[w] = load_state(store, pick["state_key"], pick["state_sha256"])
        material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=arm.core_margin))
        state, plan = ce.render_round20(arm, material, job, predicted_seconds(pin, texts[i]), model, vocab, order=None, sample_id=f"round15-eval-{VM.FORM}@predicted:{i}", space=None)
        wrist = motion_rows([state], [state], FPS)[0]["wrist_speed"]
        misses += official_misses(sign, stored, frames, dict(state_frames=len(state.timestamps), plan_frames=plan["frames"], wrist=wrist))
        rows.append(dict(clip=i, sign=sign, empty=False, frames=plan["frames"], words=list(job["words"]), state=state, recon=P.decoded_form("round_trip", state, tokenizer, None)))
    return rows, misses


def build_official(store, args) -> int:
    records, declared, described = L.open_read_list(store, args.smoke_train)
    rows, misses = official_rows(store, records, declared, args.model_file, len(records))
    out = Path(args.built) / "official"
    for row in rows:
        state, recon = row.pop("state", None), row.pop("recon", None)
        if state is not None:
            row["states"] = dict(official_predicted=save_state(state, out / "official_predicted" / f"{tag(row['sign'])}.npz"),
                                 official_predicted_recon=save_state(recon, out / "official_predicted_recon" / f"{tag(row['sign'])}.npz"))
    return finish_build(store, args, "official", dict(kind=f"{PROBE}-build-official", declared_read=declared, list=described, rows=rows), misses)


def oracle_loaders(store, device: str, work: Path):
    """(serve, neutral): ``serve(record)`` is the record as the prior's dataset serves it; ``neutral(state, entry)`` is d2's codes of it decoded as a generation, no gains: ``parent_controls.round_tripper`` split in two, the same calls."""
    from signtranslator.data_engineering.corpus_manifest import ContentCache
    from build_recon_states import decode_state, load_tokenizer, serve
    from exposure_diagnostic import make_post
    raw = store.get(L.TOKENIZER)
    P.check_sha(raw, L.TOKENIZER_SHA, L.TOKENIZER)
    tokenizer, _ = load_tokenizer(raw, device)
    post = make_post(None)
    template = R.load_template(store)
    cache = ContentCache(work / "cache-words", 2_000_000_000)

    def served(record: dict, entry: str):
        PC.check_word_record(record)
        return serve(record, template, cache=cache, fetch=store.get)

    def neutral(state, entry: str):
        return decode_state(state, tokenizer, tokenizer.config.motion, post, text=entry, device=device)
    return served, neutral


def same_rows(mine: list[dict], stored: list[dict]) -> bool:
    return [PC.clean_word(w) for w in mine] == stored


def oracle_clip(row: dict, ctx, real, clip_of, true_frames: int, render) -> dict:
    """{kind: dict(state or None, frames)} of one stored oracle row, with ``rebuilt`` (the neutral recipe's state), ``words`` and ``dropped`` for the control. ``clip_of(fill, record, served, entry)`` gives a picked clip under a fill; ``render(material, job, seconds, sample_id)`` the plan's state."""
    from signtranslator.generation.composition_v2 import predicted_seconds
    import round15_stage2 as r2
    entries = list(row["composition_words"])
    empty = {kind: dict(state=None, frames=row["frames"] if ORACLE_KINDS[kind][1] == "predicted" else true_frames) for kind in ORACLE_KINDS}
    if not entries:
        return dict(empty, rebuilt=None, words=[], dropped=[])
    picked = [real.of(e) for e in entries]
    kept = [p for p, x in enumerate(picked) if x is not None]
    dropped = [dict(word=entries[p], reason=PC.drop_reason(entries[p], ctx, real)) for p, x in enumerate(picked) if x is None]
    if not kept:
        return dict(empty, rebuilt=None, words=[], dropped=dropped)
    words = [entries[p] for p in kept]
    job = dict(words=words, weights=r2.plan_words(words, ctx.plan_model, ctx.vocab)["weights"])
    records = [picked[p][0] for p in kept]
    seconds = dict(predicted=predicted_seconds(ctx.duration, row["text"]), true=true_frames / FPS)

    def material(fill):
        loaded = {r["sign"]: clip_of(fill, r, picked[p][1], entries[p]) for r, p in zip(records, kept)}
        return r2.oracle_material(job, row["clip"], None, loaded=loaded, load=PC._never, rule=None, timing=PC.TIMING, fractions=ctx.fractions, margin=PC.CORE_MARGIN, tighten=False, records=records)
    neutral = material("neutral")
    out = dict(rebuilt=render(neutral, job, seconds["predicted"], f"parent-controls-oracle:{row['clip']}"),
               words=[{k: s.get(k) for k in ("word", "sign", "corpus", "lo", "hi", "reason")} for s in neutral["segments"]], dropped=dropped)
    made = {fill: material(fill) for fill in FILLS}
    for kind, (fill, length) in ORACLE_KINDS.items():
        if [(s["lo"], s["hi"]) for s in made[fill]["segments"]] != [(s["lo"], s["hi"]) for s in neutral["segments"]]:
            raise SystemExit(f"clip {row['clip']} {kind}: another cut than the stored recipe's")
        out[kind] = dict(state=render(made[fill], job, seconds[length], f"{PROBE}-{kind}:{row['clip']}"), frames=row["frames"] if length == "predicted" else true_frames)
    return out


def state_gap(state, row: dict, store) -> dict:
    """The rebuilt O4 state against the stored one, report only: the same bytes; the same clock, channels and marks; the largest value difference."""
    from build_recon_states import state_bytes
    from evaluate_text_to_motion import load_state
    if state_bytes(state)[1] == row["state_sha256"]:
        return dict(byte_identical=True, same_clock_and_marks=True, max_abs=0.)
    stored = load_state(store, row["state_key"], row["state_sha256"])
    if len(state.timestamps) != len(stored.timestamps) or not np.array_equal(state.timestamps, stored.timestamps) or set(state.channels) != set(stored.channels):
        return dict(byte_identical=False, same_clock_and_marks=False, max_abs=None)
    marks = all(np.array_equal(c.valid, stored.channels[n].valid) for n, c in state.channels.items())
    gap = max(float(np.abs(np.asarray(c.values, np.float64) - np.asarray(stored.channels[n].values, np.float64)).max(initial=0.)) for n, c in state.channels.items())
    return dict(byte_identical=False, same_clock_and_marks=marks, max_abs=round(gap, 6))


def oracle_misses(row: dict, made: dict, store, true_frames: int) -> tuple[list[str], dict | None]:
    """The rows control of one clip (words, dropped words, emptiness and frames as stored, and on a non-empty clip the rebuilt O4 state's clock and marks as the stored
    state's: a difference is a miss) and, report only, the rebuilt state's bytes and values against the stored one."""
    sign, misses = row["sign"], []
    if not same_rows(made["words"], row["words"]):
        misses.append(f"{sign}: words, picks or cuts differ from the stored row")
    if made["dropped"] != row["dropped"]:
        misses.append(f"{sign}: dropped words differ from the stored row")
    if (made["rebuilt"] is None) != bool(row["empty"]):
        misses.append(f"{sign}: empty here {made['rebuilt'] is None}, stored {row['empty']}")
    for kind, (_, length) in ORACLE_KINDS.items():
        state, want = made[kind]["state"], row["frames"] if length == "predicted" else true_frames
        if state is not None and len(state.timestamps) != want:
            misses.append(f"{sign} {kind}: {len(state.timestamps)} frames, not {want}")
    gap = state_gap(made["rebuilt"], row, store) if made["rebuilt"] is not None and not row["empty"] else None
    if gap is not None and not gap["same_clock_and_marks"]:
        misses.append(f"{sign}: the rebuilt O4 state has another clock, channels or marks than the stored state")
    return misses, gap


def rebuild_notes(tally: dict) -> list[str]:
    """The declared non-gating ALERT: fewer than all non-empty clips' rebuilt O4 states byte-identical to the stored ones."""
    if tally["byte_identical"] < tally["non_empty"]:
        return [f"{tally['byte_identical']} of {tally['non_empty']} non-empty clips' rebuilt O4 states are byte-identical to the stored states (largest value difference: median "
                f"{tally['max_abs_median']}, max {tally['max_abs_max']}); non-gating: the stored O4 states are what the instruments read"]
    return []


def rebuild_tally(gaps: list[dict]) -> dict:
    """Report only: how far the rebuilt O4 states sit from the stored ones."""
    values = [g["max_abs"] for g in gaps if g["max_abs"] is not None]
    return dict(non_empty=len(gaps), byte_identical=sum(g["byte_identical"] for g in gaps), same_clock_and_marks=sum(g["same_clock_and_marks"] for g in gaps),
                within_1e5=sum(v <= PC.IDENTITY_TOLERANCE for v in values), max_abs_median=round(float(np.median(values)), 6) if values else None, max_abs_max=round(max(values), 6) if values else None)


def build_oracle(store, args) -> int:
    import round15_stage2 as r2
    if args.draw not in DRAWS:
        raise SystemExit(f"--draw {args.draw}: one of {DRAWS}")
    records, declared, described = L.open_read_list(store, args.smoke_train)
    refs = L.load_states(store, records)
    composed = PC.load_composed(store, COMPOSED, args.draw, records, declared, "v1")["oracle"]
    ctx = PC.load_context(store, args.model_file)
    tokenizer = L.load_tokenizer(store)
    served, neutral = oracle_loaders(store, args.device, Path(args.built) / "work" / f"draw{args.draw}")
    real = PC.RealClips(ctx.pools, args.draw, served)
    memo = {}                                 # one sentence's filled clips, cleared per sentence: bounded memory

    def clip_of(fill, record, state, entry):
        key = (fill, record["sign"])
        if key not in memo:
            memo[key] = neutral(state, entry) if fill == "neutral" else fill_clip(fill, state, tokenizer)
        return memo[key]

    def render(material, job, seconds, sample_id):
        return r2.render_form(material, job, seconds, ctx.model, timing=PC.TIMING, sample_id=sample_id)[0]
    out = Path(args.built) / part_dir("oracle", args.draw)
    rows, misses, gaps = [], [], []
    started = time.time()
    for n, (row, ref) in enumerate(zip(composed, refs)):
        memo.clear()
        made = oracle_clip(row, ctx, real, clip_of, len(ref.timestamps), render)
        missed, gap = oracle_misses(row, made, store, len(ref.timestamps))
        misses += missed
        states = {kind: save_state(made[kind]["state"], out / kind / f"{tag(row['sign'])}.npz") for kind in ORACLE_KINDS if made[kind]["state"] is not None}
        rows.append(dict(clip=row["clip"], sign=row["sign"], empty=made["rebuilt"] is None, frames={kind: made[kind]["frames"] for kind in ORACLE_KINDS}, words=[PC.clean_word(w) for w in made["words"]], dropped=made["dropped"], states=states, rebuilt_against_stored=gap))
        gaps += [gap] if gap is not None else []
        if (n + 1) % 100 == 0:
            print(f"draw {args.draw}: {n + 1}/{len(composed)} clips, {time.time() - started:.0f} s", flush=True)
    with_pool, not_served = real.entries_with_a_pool(), real.entries_not_served()
    tally = rebuild_tally(gaps)
    index = dict(kind=f"{PROBE}-build-oracle", declared_read=declared, list=described, draw=args.draw, stored_index=dict(key=PC.index_key(COMPOSED, args.draw), sha256=PC.COMPOSED_INDEX[args.draw]),
                 rebuilt_against_stored=tally, notes=rebuild_notes(tally), picks_not_served=real.failed, entries_with_a_pool=with_pool, entries_not_served=not_served, seconds=round(time.time() - started, 1), rows=rows)
    return finish_build(store, args, "oracle", index, misses)


def run_build(args) -> int:
    import torch
    from train_text_to_motion import make_store
    P.check_pins()
    R.check_smoke(args.smoke_train)
    torch.set_num_threads(args.threads)
    if args.part not in PARTS or (args.part == "oracle") != (args.draw is not None):
        raise SystemExit(f"--part {args.part}: one of {PARTS}; --draw with oracle only")
    if Path(args.summary_file).exists():
        raise SystemExit(f"{args.summary_file} exists (write-once)")
    index = Path(args.built) / part_dir(args.part, args.draw) / "index.json"
    if index.exists():
        raise SystemExit(f"{index} exists: a build is never reused; a rerun needs a fresh --built")
    store = make_store(args.store)
    return dict(monocular=build_monocular, official=build_official, oracle=build_oracle)[args.part](store, args)


# ---- reads ---------------------------------------------------------------------------------------------------------------------

def form_names(which: str) -> list[str]:
    if which == "control":
        return list(CONTROL_FORMS)
    if which == "new":
        return list(NEW_FORMS)
    names = [f for f in which.split(",") if f]
    unknown = [f for f in names if f not in FORMS]
    if unknown:
        raise SystemExit(f"unknown forms {unknown}")
    return names


def split_oracle(name: str) -> tuple[int, str] | None:
    if not name.startswith("d") or "_oracle_" not in name:
        return None
    head, kind = name.split("_oracle_", 1)
    return int(head[1:]), kind


def load_index(built: Path, part: str, draw: int | None, declared: bool) -> dict:
    """A build's index of this code and list, passed: a build that missed its control, or of another read, refuses."""
    path = Path(built) / part_dir(part, draw) / "index.json"
    index = json.loads(path.read_bytes())
    if index.get("reproduced") is not True or index.get("declared_read") != declared or index.get("code_digest") != code_digest():
        raise SystemExit(f"{path}: not a passed build of this code and list")
    return index


def built_rows(index: dict, records, declared: bool) -> list[dict]:
    """The build's rows in the read list's order: on a declared read by sign, every record; in a smoke, by position."""
    rows = index["rows"]
    if declared:
        by_sign = {r["sign"]: r for r in rows}
        if sorted(by_sign) != sorted(r["sign"] for r in records):
            raise SystemExit("a build holds other clips than the read list")
        return [by_sign[r["sign"]] for r in records]
    if len(rows) < len(records):
        raise SystemExit(f"the smoke's build holds {len(rows)} rows, not {len(records)}")
    return rows[:len(records)]


def load_built(built: Path, part: str, draw: int | None, kind: str, row: dict, ref, frames: int):
    """A built state by its hash; a row with no words is the reference's blank held for ``frames`` frames."""
    from signtranslator.pose.multichannel import MultichannelMotion
    if row["empty"]:
        return C.blank_at_length(ref, frames)
    path = Path(built) / part_dir(part, draw) / kind / f"{tag(row['sign'])}.npz"
    return MultichannelMotion.load(path, expected_sha256=row["states"][kind])


def build_new(name: str, built: Path, records, refs, declared: bool, frames: list[int]) -> tuple[list[int], list]:
    every = list(range(len(records)))
    if name in MONO_NEW:
        index = load_index(built, "monocular", None, declared)
        by_sign = {r["sign"]: r for r in index["rows"]}
        kept = [i for i, r in enumerate(records) if r["sign"] in by_sign] if declared else [r["index"] for r in index["rows"]]
        return kept, [load_built(built, "monocular", None, name, dict(by_sign[records[i]["sign"]], empty=False), refs[i], frames[i]) for i in kept]
    if name in ("official_predicted", *OFFICIAL_NEW):
        rows = built_rows(load_index(built, "official", None, declared), records, declared)
        return every, [load_built(built, "official", None, name, row, refs[i], row["frames"]) for i, row in enumerate(rows)]
    k, kind = split_oracle(name)
    rows = built_rows(load_index(built, "oracle", k, declared), records, declared)
    return every, [load_built(built, "oracle", k, kind, row, refs[i], row["frames"][kind]) for i, row in enumerate(rows)]


def build_control(name: str, store, records, refs, clips, tokenizer, declared: bool, frames: list[int], built: Path) -> tuple[list[int], list]:
    every = list(range(len(records)))
    if name in ANCHORS:
        kept, states, _ = SYM.build_form(name, refs, clips, tokenizer)
        return kept, states
    if name == "round_trip_monocular":
        kept, states, _ = R.build_form(name, refs, clips, tokenizer)
        return kept, states
    if name == "blank_predicted":
        return every, [C.blank_at_length(ref, f) for ref, f in zip(refs, frames)]
    if name == "official_predicted":
        return build_new(name, built, records, refs, declared, frames)
    k, _ = split_oracle(name)
    rows = PC.load_composed(store, COMPOSED, k, records, declared, "v1")["oracle"]
    return every, PC.read_states(store, rows, refs)


def require_control(declared: bool, names, out_dir: Path, instrument: str) -> None:
    """A declared read reads no new form on an instrument without that instrument's passed control of this code."""
    if declared and any(n not in CONTROL_FORMS for n in names):
        passed_control(out_dir, instrument)


def passed_control(out_dir: Path, instrument: str, place: dict | None = None) -> dict:
    """The instrument's passed control of this code, in this environment (``place``: a recovered read's own environment, by default this machine's)."""
    control = R.passed_control(out_dir, code_digest(), P.environment() if place is None else place)
    if control.get("instrument") != instrument:
        raise SystemExit(f"{out_dir}/control.json is not {instrument}'s")
    return control


def run_read(args) -> int:
    import torch
    from train_text_to_motion import make_store
    P.check_pins()
    R.check_smoke(args.smoke_train)
    PC.check_instrument(args.instrument)
    torch.set_num_threads(args.threads)
    names = form_names(args.forms)
    out_dir = Path(args.out_dir)
    stored = [n for n in names if (out_dir / f"form-{n}.json").exists()]
    if stored and not args.resume:
        raise SystemExit(f"{out_dir / f'form-{stored[0]}.json'} exists (write-once)")
    names = [n for n in names if n not in stored]
    if not names:
        print(json.dumps(dict(read=0, stored=len(stored))), flush=True)
        return 0
    store = make_store(args.store)
    records, declared, described = L.open_read_list(store, args.smoke_train)
    R.check_lookup_records(records, declared)
    digest, place = code_digest(), P.environment()
    require_control(declared, names, out_dir, args.instrument)
    texts, signs, groups = [r["text"] for r in records], [r["sign"] for r in records], [r["signer_component"] for r in records]
    refs = L.load_states(store, records)
    frames = predicted_frames(texts)
    clips = []
    if any(n in ("real_monocular", "nearest_monocular", "still_monocular", "round_trip_monocular") for n in names):
        clips, lost, _ = R.open_monocular(store, records, refs, declared)
        if declared and lost:
            raise SystemExit(f"{len(lost)} D20 clips have no monocular state")
    tokenizer = L.load_tokenizer(store) if any(n in ANCHORS or n == "round_trip_monocular" for n in names) else None
    candidates = M.retrieval_candidates(len(texts), W.CANDIDATES, seed=0)
    reader = PC.load_instrument(args.instrument, store, args)
    for name in names:
        started = time.time()
        if name in CONTROL_FORMS:
            kept, states = build_control(name, store, records, refs, clips, tokenizer, declared, frames, Path(args.built))
        else:
            kept, states = build_new(name, Path(args.built), records, refs, declared, frames)
        W.check_every_clip(name, kept, records, declared)
        built = time.time()
        raw = reader.read(states, texts, candidates[kept], group=args.nll_group)
        validity = [R.part_validity(s) for s in states]
        report = dict(kind=f"{PROBE}-form", report_only=True, form=name, instrument_name=args.instrument, declared_read=declared, list=described, code_digest=digest, rule_sha256=rule_sha256(), environment=place, instrument=reader.info,
                      signs=[signs[i] for i in kept], groups=[groups[i] for i in kept], references=[texts[i] for i in kept], hypotheses=raw["hypotheses"], nll=np.round(raw["nll"], 5).tolist(),
                      frames=[len(s.timestamps) for s in states], seconds_over_reference=[round(len(s.timestamps) / max(len(refs[i].timestamps), 1), 5) for s, i in zip(states, kept)],
                      valid_frame_share=[R.valid_frame_share(s) for s in states], part_validity={part: [v[part] for v in validity] for part in R.PARTS},
                      build_seconds=round(built - started, 2), read_seconds=round(time.time() - built, 2), peak_rss_bytes=P.peak_rss_bytes(), gpu_peak_reserved_bytes=P.gpu_peak_reserved_bytes())
        P.write_report_once(out_dir / f"form-{name}.json", report)
        print(json.dumps({f"{args.instrument}:{name}": dict(clips=len(kept), read_seconds=report["read_seconds"])}), flush=True)      # no figure: the numbers stay in the form
        del states, raw
    return 0


# ---- controls ------------------------------------------------------------------------------------------------------------------

def a10_row(read: dict, a10: dict, form: str) -> dict:
    """A read against the stored a10 report's ``form``, clip by clip in this read's order: at least 0.98 of hypotheses identical, BLEU within 0.05, own-reference NLL within 0.001 (a10 stores mean log-probability per reference token, so NLL = -that). Other clips refuse (a miss)."""
    if sorted(read["signs"]) != sorted(a10["signs"]) or len(read["signs"]) != len(a10["signs"]):
        return dict(misses=["other clips than a10's"])
    where = {s: i for i, s in enumerate(a10["signs"])}
    pick = [where[s] for s in read["signs"]]
    if [a10["references"][i] for i in pick] != read["references"]:
        return dict(misses=["other references than a10's"])
    hyps = [a10["forms"][form]["hypotheses"][i] for i in pick]
    own = np.array([np.nan if a10["likelihood"]["per_form"][form][i] is None else -float(a10["likelihood"]["per_form"][form][i]) for i in pick], np.float64)
    identical = float(np.mean([a == b for a, b in zip(read["hypotheses"], hyps)]))
    bleu, there = corpus_bleu(read["hypotheses"], read["references"]), corpus_bleu(hyps, read["references"])
    gap = np.abs(np.asarray(read["nll"], np.float64)[:, 0] - own)
    mean_gap = float(gap[np.isfinite(gap)].mean()) if np.isfinite(gap).any() else float("inf")
    row = dict(bleu=bleu, stored_bleu=there, bleu_gap=abs(bleu - there), identical=identical, nll_mean_absolute_difference=mean_gap, missing_nll=int((~np.isfinite(own)).sum()))
    row["misses"] = [why for why, bad in (("BLEU", abs(bleu - there) > P.CANARY["bleu_tolerance"]), ("hypotheses", identical < P.CANARY["identical"]), ("NLL", mean_gap > P.CANARY["nll"])) if bad]
    return row


def extra_stored(instrument: str, store) -> dict:
    """The stored reads this read adds to W3's controls, by their pins: v1's path read, a10 and oracle reads; the parent's and the mirror's oracle reads."""
    out = {oracle_form(k, "stored"): load_oracle_stored(store, instrument, k) for k in ORACLE_STORED[instrument]}
    if instrument == "v1":
        out["round_trip_monocular"] = load_path_read(store, "round_trip_monocular")
        out["a10"] = load_a10(store)
    return out


def extra_rows(instrument: str, reads: dict, stored: dict) -> tuple[dict, list[str]]:
    """This read's added exact comparisons and their misses. Pure: the stores are read by the caller."""
    pairs = [(oracle_form(k, "stored"), oracle_form(k, "stored")) for k in ORACLE_STORED[instrument]]
    if instrument == "v1":
        pairs.append(("round_trip_monocular", "round_trip_monocular"))
    rows, misses = W.compare(reads, stored, pairs)
    if instrument == "v1":
        for mine, form in (("blank_predicted", BLANK_PREDICTED), ("official_predicted", PREDICTED)):
            rows[f"{mine}~a10"] = a10_row(reads[mine], stored["a10"], form)
            misses += [f"{mine}~a10 {m}" for m in rows[f"{mine}~a10"]["misses"]]
    return rows, misses


def run_control(args) -> int:
    """Exit 3, voiding this instrument's read, unless every control form reproduces its stored read. A smoke compares nothing and says so."""
    from train_text_to_motion import make_store
    P.check_pins()
    PC.check_instrument(args.instrument)
    out = Path(args.out_dir)
    store = make_store(args.store)
    reads = {n: json.loads((out / f"form-{n}.json").read_bytes()) for n in CONTROL_FORMS}
    if not reads["real_two_view"]["declared_read"]:
        result = dict(instrument=args.instrument, control="not applicable: a smoke reads train clips; nothing compared", reproduced=True, smoke=True, code_digest=code_digest(), rule_sha256=rule_sha256(), environment=P.environment())
        if not (out / "control.json").exists():
            P.write_report_once(out / "control.json", result)
        print(json.dumps(dict(instrument=args.instrument, control="smoke", reproduced=True)), flush=True)
        return 0
    digest, place = P.check_same_run(reads, f"{args.instrument}'s control forms")
    stored = W.stored_for(args.instrument, store)
    canary_report = mirror_report = None
    if args.instrument == "v1":
        canary_report = pinned_json(store, P.CANARY_REPORT, P.CANARY_REPORT_SHA)
    if args.instrument == "mirror":
        mirror_report = PC.load_mirror_report(store)
    rows, misses = W.control_rows(args.instrument, reads, stored, canary_report, mirror_report)
    more, more_misses = extra_rows(args.instrument, reads, extra_stored(args.instrument, store))
    result = dict(instrument=args.instrument, stored=rows, added=more, misses=misses + more_misses, reproduced=not (misses + more_misses), code_digest=digest, rule_sha256=rule_sha256(), environment=place)
    if not (out / "control.json").exists():
        P.write_report_once(out / "control.json", result)
    print(json.dumps(dict(instrument=args.instrument, reproduced=result["reproduced"], misses=len(result["misses"]))), flush=True)      # counts only: the rows stay in control.json
    if result["reproduced"]:
        return 0
    key = f"{args.void_prefix.rstrip('/')}/{args.instrument}-{digest}.json"
    if not store.exists(key):
        store.put(key, json.dumps(dict(kind=f"{PROBE}-void", instrument=args.instrument, code_digest=digest, environment=place, control=result), indent=1, sort_keys=True, default=str).encode())
    print(f"ALERT {args.instrument}'s control forms do not reproduce their stored reads ({len(result['misses'])} misses, in control.json). Its read is void: no new form follows on it, no retry", flush=True)
    return 3


# ---- the measures (the declared rule's arithmetic) ------------------------------------------------------------------------------

def quantiles(values, level: float = .95) -> list | None:
    """The central ``level`` percentile interval of the finite values, unrounded (the gates read these; only displays round)."""
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    tail = (1 - level) / 2 * 100
    return [float(np.percentile(v, tail)), float(np.percentile(v, 100 - tail))]


def rounded(value, places: int = 5):
    """A display copy: every float rounded to ``places``. Nothing gates on it."""
    if isinstance(value, float):
        return round(value, places)
    if isinstance(value, dict):
        return {k: rounded(v, places) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, places) for v in value]
    return value


def own_nll(read: dict) -> np.ndarray:
    return np.asarray(read["nll"], np.float64)[:, 0]


def likelihood_difference(a: dict, b: dict) -> np.ndarray:
    """Per clip, the likelihood of form ``a`` minus that of form ``b`` (nats): NLL under b minus NLL under a, own reference. Negative: ``a`` makes the reference less likely than ``b`` does."""
    return own_nll(b) - own_nll(a)


def single_pair(a: dict, b: dict, idx: np.ndarray) -> dict:
    """a - b on one set of clips: likelihood (mean per clip) and BLEU (corpus), each with its paired 95% clip bootstrap."""
    d = likelihood_difference(a, b)
    sa, sb = M.bleu_statistics(a["hypotheses"], a["references"]), M.bleu_statistics(b["hypotheses"], b["references"])
    bleu = float(M.bleu_from_statistics(sa.sum(0)) - M.bleu_from_statistics(sb.sum(0)))
    bleu_draws = M.bleu_from_statistics(sa[idx].sum(1)) - M.bleu_from_statistics(sb[idx].sum(1))
    return dict(likelihood=dict(point=float(d.mean()), ci95=quantiles(d[idx].mean(1)), envelope=quantiles(d[idx].mean(1))),
                bleu=dict(point=bleu, ci95=quantiles(bleu_draws), envelope=quantiles(bleu_draws)), clips=len(d), sd_per_clip=float(np.std(d, ddof=1)) if len(d) > 1 else None)


def t_interval(values) -> list:
    """The 95% t interval of the mean over the four draws (df 3)."""
    v = np.asarray(values, np.float64)
    if len(v) != len(DRAWS):
        raise SystemExit(f"the t interval is declared over {len(DRAWS)} draws, not {len(v)}")
    half = T_975_DF3 * float(np.std(v, ddof=1)) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def envelope(*intervals) -> list | None:
    """The interval both must agree on: the lower of the lower bounds and the higher of the upper bounds. Any missing interval: none."""
    if any(i is None for i in intervals):
        return None
    return [min(i[0] for i in intervals), max(i[1] for i in intervals)]


def draw_pair(a: list[dict], b: list[dict], clip_idx: np.ndarray, draw_idx: np.ndarray) -> dict:
    """a - b over draws, paired within draw on the same clips: the point is the mean over draws; the two-way bootstrap resamples clips and draws together; the t interval is over the per-draw values (df 3)."""
    d = np.stack([likelihood_difference(x, y) for x, y in zip(a, b)])                 # (draws, clips)
    stats = [(M.bleu_statistics(x["hypotheses"], x["references"]), M.bleu_statistics(y["hypotheses"], y["references"])) for x, y in zip(a, b)]
    per_draw_bleu = np.array([float(M.bleu_from_statistics(sx.sum(0)) - M.bleu_from_statistics(sy.sum(0))) for sx, sy in stats])
    per_draw_lik = d.mean(1)
    boot_lik = d[draw_idx[:, :, None], clip_idx[:, None, :]].mean((1, 2))
    bleu_by_draw = np.stack([M.bleu_from_statistics(sx[clip_idx].sum(1)) - M.bleu_from_statistics(sy[clip_idx].sum(1)) for sx, sy in stats], 1)     # (boot, draws)
    boot_bleu = np.take_along_axis(bleu_by_draw, draw_idx, 1).mean(1)
    lik = dict(point=float(d.mean()), bootstrap=quantiles(boot_lik), t=t_interval(per_draw_lik), per_draw=[float(x) for x in per_draw_lik])
    bleu = dict(point=float(per_draw_bleu.mean()), bootstrap=quantiles(boot_bleu), t=t_interval(per_draw_bleu), per_draw=[float(x) for x in per_draw_bleu])
    for row in (lik, bleu):
        row["envelope"] = envelope(row["bootstrap"], row["t"])
    return dict(likelihood=lik, bleu=bleu, draws=len(a), clips=d.shape[1])


def quantiser_share(o1: list[dict], o2: list[dict], o3: list[dict], clip_idx, draw_idx) -> dict:
    """q = (O3 - O2) / (O1 - O2) on likelihood, pooled over draws and clips: the share of the round trip's loss that removing the quantiser recovers. Its two-way
    bootstrap resamples clips and draws as ΔO's does; a resample with a zero denominator leaves the interval undefined (None), so no part is named."""
    num = np.stack([likelihood_difference(c, b) for c, b in zip(o3, o2)])
    den = np.stack([likelihood_difference(a, b) for a, b in zip(o1, o2)])
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = num[draw_idx[:, :, None], clip_idx[:, None, :]].mean((1, 2)) / den[draw_idx[:, :, None], clip_idx[:, None, :]].mean((1, 2))
    point = float(num.mean() / den.mean()) if den.mean() != 0 else None
    return dict(point=point, bootstrap=quantiles(boot) if np.isfinite(boot).all() else None)


def level(read: dict, blank: dict) -> dict:
    margin = likelihood_difference(read, blank)
    return dict(bleu=stored_bleu(read), likelihood_minus_blank=float(margin.mean()))


def restrict(read: dict, signs: list[str]) -> dict:
    where = {s: i for i, s in enumerate(read["signs"])}
    pick = [where[s] for s in signs]
    out = dict(read)
    for key in ("signs", "groups", "references", "hypotheses", "nll", "frames", "seconds_over_reference", "valid_frame_share"):
        if key in read:
            out[key] = [read[key][i] for i in pick]
    out["part_validity"] = {k: [v[i] for i in pick] for k, v in read.get("part_validity", {}).items()}
    return out


def primary(reads: dict, *, boot: int = BOOT, seed: int = 0) -> dict:
    """Every declared measure and the report-only rows, on the clips every form shares."""
    n = len(reads["real_two_view"]["signs"])
    rng = np.random.default_rng(seed)
    clip_idx = rng.integers(0, n, (boot, n))
    draw_idx = rng.integers(0, len(DRAWS), (boot, len(DRAWS)))
    oracle = {kind: [reads[oracle_form(k, kind)] for k in DRAWS] for kind in (*ORACLE_KINDS, "stored")}
    out = dict(
        delta_r=single_pair(reads["rt_nearest_monocular_predicted"], reads["nearest_monocular_predicted"], clip_idx),
        delta_o=draw_pair(oracle["rt_nearest_predicted"], oracle["nearest_predicted"], clip_idx, draw_idx),
        q=quantiser_share(oracle["nearest_predicted"], oracle["rt_nearest_predicted"], oracle["noquant_predicted"], clip_idx, draw_idx),
        recon=single_pair(reads["official_predicted_recon"], reads["official_predicted"], clip_idx),
        report_only=dict(
            true_length_mono=single_pair(reads["round_trip_monocular"], reads["nearest_monocular"], clip_idx),
            true_length_oracle=draw_pair(oracle["rt_nearest_true"], oracle["nearest_true"], clip_idx, draw_idx),
            neutral_decode_against_round_trip=draw_pair(oracle["stored"], oracle["rt_nearest_predicted"], clip_idx, draw_idx),     # O4 - O2: the neutral decode path versus the round trip
            noquant_mono=single_pair(reads["noquant_nearest_monocular_predicted"], reads["rt_nearest_monocular_predicted"], clip_idx),
            noquant_oracle=draw_pair(oracle["noquant_predicted"], oracle["rt_nearest_predicted"], clip_idx, draw_idx),
            predicted_against_true_mono=single_pair(reads["nearest_monocular_predicted"], reads["nearest_monocular"], clip_idx)))
    return out


def at_predicted_length(name: str) -> bool:
    """Whether a form runs at the predicted length (its margin is over blank_predicted) rather than at its clip's own (over blank)."""
    if name in ("blank_predicted", "official_predicted", *OFFICIAL_NEW, *MONO_NEW, *ORACLE_STORED_FORMS):
        return True
    oracle = split_oracle(name)
    return oracle is not None and oracle[1].endswith("predicted")


def levels_of(reads: dict) -> dict:
    """Each form's BLEU and its margin over its own blank: predicted forms over blank_predicted, true-length forms over blank (report only)."""
    out = {}
    for name, read in reads.items():
        blank = "blank_predicted" if at_predicted_length(name) else "blank"
        out[name] = dict(level(read, reads[blank]), blank=blank)
    return out


def load_reads(out_dir: Path, instrument: str) -> dict:
    reads = {}
    for name in FORMS:
        path = out_dir / f"form-{name}.json"
        if path.exists():
            read = json.loads(path.read_bytes())
            if read.get("form") != name or read.get("instrument_name") != instrument:
                raise SystemExit(f"{path}: not {instrument}'s {name}")
            reads[name] = read
    missing = [n for n in FORMS if n not in reads]
    if missing:
        raise SystemExit(f"{out_dir}: missing forms {missing}")
    P.check_same_run(reads, f"{instrument}'s forms")
    if len({(r["declared_read"], json.dumps(r["list"], sort_keys=True)) for r in reads.values()}) != 1:
        raise SystemExit(f"{out_dir}: forms of different lists, or a smoke mixed with a declared read")
    if {r.get("rule_sha256") for r in reads.values()} != {rule_sha256()}:
        raise SystemExit(f"{out_dir}: forms read under another rule file than this one")
    return reads


def merge_alerts(reads: dict, shared: int, declared: bool) -> list[str]:
    """A declared report's alerts (an alerted report counts as failed): fewer than 475 shared clips; blank reading at or above real two-view."""
    alerts = []
    if declared and shared < SHARED_FLOOR:
        alerts.append(f"{shared} shared clips, under {SHARED_FLOOR}")
    if declared and stored_bleu(reads["blank"]) >= stored_bleu(reads["real_two_view"]):
        alerts.append("blank reads at or above real two-view")
    return alerts


def run_merge(args) -> int:
    P.check_pins()
    PC.check_instrument(args.instrument)
    return merge_instrument(Path(args.out_dir), args.instrument, args.output_file)


def merge_instrument(out_dir: Path, instrument: str, output_file, place: dict | None = None) -> int:
    """One instrument's report from its forms and, on a declared read, its passed control (in ``place``: see ``passed_control``)."""
    L.refuse_existing(None, None, output_file)
    all_reads = load_reads(out_dir, instrument)
    first = all_reads["real_two_view"]
    declared = first["declared_read"]
    control = passed_control(out_dir, instrument, place) if declared else None
    common = set.intersection(*(set(r["signs"]) for r in all_reads.values()))
    shared = [s for s in first["signs"] if s in common]
    if len(shared) < 2:
        raise SystemExit("the forms share fewer than two clips")
    reads = {n: restrict(r, shared) for n, r in all_reads.items()}
    measures = primary(reads)
    alerts = merge_alerts(reads, len(shared), declared)
    report = dict(kind=f"{PROBE}-report", report_only=True, note=NOT_DECIDED, instrument_name=instrument, instrument=first["instrument"], declared_read=declared,
                  smoke=None if declared else "SMOKE: plumbing, not a read", list=first["list"], code_digest=first["code_digest"], rule_sha256=rule_sha256(), environment=first["environment"],
                  clips=dict(list=len(first["signs"]), shared=len(shared)), measures=measures, levels=levels_of(reads), control=control, alerts=alerts,
                  resources={n: {k: r.get(k) for k in ("read_seconds", "build_seconds", "peak_rss_bytes", "gpu_peak_reserved_bytes")} for n, r in all_reads.items()})
    L.write_once(None, None, output_file, report)
    print(json.dumps(dict(merged=str(output_file), instrument=instrument, shared=len(shared), alerts=len(alerts))), flush=True)      # no figure: the measures stay in the report
    return 0


# ---- the outcome (the declared rule) -------------------------------------------------------------------------------------------

def gates(v1: dict, parent: dict | None) -> dict:
    """Each candidate condition and each closing condition of the declared rule, from v1's measures and the parent's (None: void, failed or not read)."""
    dr, do, rc = v1["delta_r"], v1["delta_o"], v1["recon"]
    upper_below = lambda interval: interval is not None and interval[1] < 0      # noqa: E731
    lower_at_least = lambda interval, bar: interval is not None and interval[0] >= bar      # noqa: E731
    candidate = dict(
        oracle_likelihood=do["likelihood"]["point"] <= GATES["oracle_nats"] and upper_below(do["likelihood"]["envelope"]),
        mono_likelihood=dr["likelihood"]["point"] <= GATES["mono_nats"] and upper_below(dr["likelihood"]["ci95"]),
        oracle_bleu=do["bleu"]["point"] <= GATES["oracle_bleu"] and upper_below(do["bleu"]["envelope"]),
        parent_direction=parent is not None and parent["delta_o"]["likelihood"]["point"] < 0,
        recon_at_most_half=rc["likelihood"]["point"] > GATES["recon_share"] * dr["likelihood"]["point"])
    closed = dict(oracle_likelihood=lower_at_least(do["likelihood"]["envelope"], GATES["closed_nats"]), mono_likelihood=lower_at_least(dr["likelihood"]["ci95"], GATES["closed_nats"]),
                  oracle_bleu=lower_at_least(do["bleu"]["envelope"], GATES["closed_bleu"]))
    return dict(candidate=candidate, closed=closed)


def named_part(q: dict) -> str:
    """The part q names, only when its point and its whole bootstrap interval lie in one part's region (codebook: q >= 0.5; autoencoder: q <= 0.25, both inclusive)."""
    p, interval = q.get("point"), q.get("bootstrap")
    if p is None or interval is None:
        return "not named: q or its interval is undefined"
    if p >= GATES["codebook_q"] and interval[0] >= GATES["codebook_q"]:
        return "codebook or quantiser"
    if p <= GATES["autoencoder_q"] and interval[1] <= GATES["autoencoder_q"]:
        return "autoencoder (latent rate or decoder)"
    return "not named: q's interval is not wholly inside one part's region"


LEADS = dict(
    candidate="A tokenizer upgrade becomes a phase-3 candidate. Candidate status allows only the evidence rule's local test: a 200-clip overfit beating d2 on round-trip fidelity and on this read's forms, before any pod.",
    closed="Closed for phase 3: d2's round trip costs real monocular and stitched real words too little at predicted timing to be a lever.",
    unresolved="Unresolved: no tokenizer work in phase 3; reported, and revisited only after the rater slot.")


def outcome(verdicts: dict, void=(), failed=()) -> dict:
    """The declared outcome from v1's measures; the parent's direction is one candidate condition; the mirror stands beside. A void or failed v1 decides nothing."""
    v1 = verdicts.get("v1")
    if v1 is None or "v1" in void or "v1" in failed:
        return dict(decision=None, void=sorted(void), failed=sorted(failed), reason="v1 was not read or its read is void: nothing follows; a rerun needs new code and a recorded cause")
    parent = verdicts.get("parent") if "parent" not in void and "parent" not in failed else None
    g = gates(v1, parent)
    if all(g["candidate"].values()):
        decision = "candidate"
    elif all(g["closed"].values()):
        decision = "closed"
    else:
        decision = "unresolved"
    beside = {k: ("void" if k in void else "failed" if k in failed else dict(delta_o=verdicts[k]["delta_o"]["likelihood"]["point"], delta_r=verdicts[k]["delta_r"]["likelihood"]["point"]))
              for k in ("parent", "mirror") if k in verdicts or k in void or k in failed}
    return dict(decision=decision, route=LEADS[decision], gates=g, part=named_part(v1["q"]) if decision == "candidate" else None, beside=beside, void=sorted(void), failed=sorted(failed))


def run_verdict(args) -> int:
    return write_verdict(args.reports or [], args.void or [], args.failed or [], args.builds or [], args.output_file)


def write_verdict(report_paths, void, failed, builds, output_file, extra: dict | None = None) -> int:
    """The declared outcome from the instruments' reports, written once; ``extra`` (a recovery's source) is recorded beside it."""
    L.refuse_existing(None, None, output_file)
    reports = [json.loads(Path(p).read_text()) for p in report_paths]
    void = [v for v in void if v]
    failed = [v for v in failed if v]
    if any(v not in INSTRUMENT_NAMES for v in void + failed) or any(r["instrument_name"] in void + failed for r in reports) or set(void) & set(failed):
        raise SystemExit(f"--void {void} --failed {failed}: instruments without a report, each named once")
    if not reports:
        raise SystemExit("no report: nothing to decide")
    names = [r["instrument_name"] for r in reports]
    if len(set(names)) != len(names) or any(n not in INSTRUMENT_NAMES for n in names):
        raise SystemExit(f"reports of {names}: one per instrument")
    if len({r["code_digest"] for r in reports}) != 1 or len({r["declared_read"] for r in reports}) != 1:
        raise SystemExit("the reports are of different code or mix a smoke with a declared read")
    rule = rule_sha256()
    if {r.get("rule_sha256") for r in reports} != {rule}:
        raise SystemExit("the reports were merged under another rule file than this one")
    declared = reports[0]["declared_read"]
    notes = build_notes(builds, reports[0]["code_digest"], declared)
    alerted = [r["instrument_name"] for r in reports if r["alerts"]]
    measures = {r["instrument_name"]: r["measures"] for r in reports if not r["alerts"]}
    result = outcome(measures, void, failed + [a for a in alerted if a not in failed])
    instruments = {r["instrument_name"]: dict(alerts=r["alerts"], delta_r=r["measures"]["delta_r"], delta_o=r["measures"]["delta_o"], q=r["measures"]["q"], recon=r["measures"]["recon"]) for r in reports}
    summary = dict(kind=f"{PROBE}-verdict", report_only=True, note=NOT_DECIDED, declared_read=declared, code_digest=reports[0]["code_digest"], rule_sha256=rule,
                   instruments=instruments, display=rounded(instruments), void=void, failed=failed, alerted=alerted, notes=notes,
                   outcome=result if declared else dict(decision=None, reason="a smoke: plumbing only", would_be=result.get("decision")), **(extra or {}))
    L.write_once(None, None, output_file, summary)
    print(json.dumps(dict(verdict=str(output_file), declared_read=declared, reports=len(reports), void=len(void), failed=len(failed), alerted=len(alerted))), flush=True)      # no outcome: it stays in the verdict
    return 0


def build_notes(paths, digest: str, declared: bool) -> list[str]:
    """The builds' non-gating notes (the O4 byte-identity ALERT), for the verdict to carry. Summaries of other code or another read refuse."""
    notes = []
    for path in paths:
        summary = json.loads(Path(path).read_text())
        if summary.get("code_digest") != digest or summary.get("declared_read") != declared or summary.get("reproduced") is not True:
            raise SystemExit(f"{path}: not a passed build of this code and read")
        notes += [f"{Path(path).stem}: {n}" for n in summary.get("notes", [])]
    return notes


def run_check(args) -> int:
    return check_report(args.report)


def check_report(path) -> int:
    """Exit 3 on broken plumbing (alerts, a declared report without its passed control). It judges no form."""
    report = json.loads(Path(path).read_text())
    problems = list(report["alerts"])
    if report.get("report_only") is not True:
        problems.append("the report does not say report_only")
    if report.get("declared_read") and not (report.get("control") or {}).get("reproduced"):
        problems.append("a declared read without its passed control")
    for line in problems:
        print(f"ALERT {line}", flush=True)                # alerts are counts and states (shared clips; blank at or above real), never a measure
    print(json.dumps(dict(problems=len(problems))), flush=True)
    return 3 if problems else 0


def check_voids(store, void_prefix: str, digest: str) -> None:
    prefix = void_prefix.rstrip("/")
    names = [*INSTRUMENT_NAMES, "build-monocular", "build-official", *(f"build-oracle-draw{k}" for k in DRAWS)]
    for name in names:
        key = f"{prefix}/{name}-{digest}.json"
        if store.exists(key):
            raise SystemExit(f"{key}: this code's read is void; a rerun needs new code")


KEPT_FOLDERS = ("smoke", "partial", "logs", "void", "started")         # the only folders under the read's prefix that a fresh full read may find


FIRST_NLL_TOLERANCE = 1e-4          # a rerun's v1 forms against the first stored ones: per-clip NLL, every column
FIRST_BLEU_PLACES = 4               # and corpus BLEU identical to 4 places


def body_of(store, key: str) -> dict:
    try:
        return json.loads(store.get(key))
    except ValueError:
        raise SystemExit(f"{key}: unreadable; nobody can tell whether v1 was read there")


def recovered_runs(store, base: str) -> dict:
    """Runs under ``partial/`` left by a recovery that failed (``d20/recovered-from.json``): {run: the files it copied, relative to its d20/}. Their v1 forms are
    copies, never a source or a first read; the reports it copied are not the instruments' own."""
    root, out = f"{base}partial/", {}
    for key in store.list(root):
        parts = key[len(root):].split("/")
        if len(parts) == 3 and parts[1:] == ["d20", "recovered-from.json"]:
            out[parts[0]] = set(body_of(store, key).get("copied", []))
    return out


MARKER_KINDS = ("v1", "recover")         # started/v1-<digest>-<run>.json before v1's first new form; started/recover-<digest>-<run>.json by a recovery's plan
POD_ID = re.compile(r"\bpod\s+[a-z0-9]{8,}\b", re.I)                  # the abandoned run's pod id, verified gone, in the cause


def started_markers(store, base: str, kind: str = "v1") -> list[dict]:
    """Every start marker of ``kind`` under ``started/``, with its run and whether that run's log stands (a marker without its run's log may still be running)."""
    out = []
    for key in store.list(f"{base}started/"):
        name = key.rsplit("/", 1)[1]
        parts = name[:-len(".json")].split("-") if name.endswith(".json") else []
        if len(parts) != 3 or parts[0] not in MARKER_KINDS:
            raise SystemExit(f"{key}: not a start marker this code wrote")
        if parts[0] != kind:
            continue
        body = body_of(store, key)
        out.append(dict(key=key, run=parts[2], code_digest=body.get("code_digest"), environment=body.get("environment"), logged=store.exists(f"{base}logs/{parts[2]}.log")))
    return out


def check_abandoned(abandoned, cause: str | None) -> None:
    """Naming a run abandoned needs a cause that records its pod id, after the operator verified the pod is gone (``runpodctl get pod <id>`` or the API)."""
    if abandoned and not (cause and POD_ID.search(cause)):
        raise SystemExit(f"--abandoned-run {' '.join(abandoned)}: first verify each run's pod is gone (runpodctl get pod <id>, or the API), then record "
                         "'pod <id>' in the cause")


def declared_logs(store, base: str) -> list[str]:
    """Logs of jobs that passed the declared rule's check (a smoke-only job logs as ``logs/smoke-<UTC>.log``): each may have read v1, so each counts as seen."""
    return [k for k in store.list(f"{base}logs/") if not k.rsplit("/", 1)[1].startswith("smoke-")]


def partial_v1(store, base: str) -> dict:
    """Every declared v1 artifact a failed or stopped run left under ``partial/<UTC>/d20/``, by run: v1's forms (``forms``, every form, controls included),
    its control (``control``), its report (``report``) and the verdict (``verdict``). Smoke runs (``smoke-<UTC>/``) and other instruments' files are not v1's read."""
    root = f"{base}partial/"
    runs: dict = {}
    copies = recovered_runs(store, base)
    for key in store.list(root):
        parts = key[len(root):].split("/")
        if len(parts) < 3 or parts[1] != "d20" or parts[0] in copies:
            continue
        run, rest = parts[0], "/".join(parts[2:])
        slot = runs.setdefault(run, dict(forms={}, control=None, report=None, verdict=None))
        if rest.startswith("v1/form-") and rest.endswith(".json") and rest.count("/") == 1:
            name = rest[len("v1/form-"):-len(".json")]
            body = body_of(store, key) if name in FORMS else None
            if body is not None and body.get("declared_read") is True and body.get("instrument_name") == "v1" and body.get("form") == name:
                slot["forms"][name] = dict(key=key, code_digest=body.get("code_digest"), rule_sha256=body.get("rule_sha256"), environment=body.get("environment"))
        elif rest == "v1/control.json":
            body = body_of(store, key)
            if body.get("instrument") == "v1" and not body.get("smoke"):
                slot["control"] = dict(key=key, reproduced=body.get("reproduced") is True, code_digest=body.get("code_digest"), rule_sha256=body.get("rule_sha256"), environment=body.get("environment"))
        elif rest in ("report-v1.json", "verdict.json"):
            if body_of(store, key).get("declared_read") is True:
                slot["report" if rest == "report-v1.json" else "verdict"] = key
    return {run: slot for run, slot in runs.items() if slot["forms"] or slot["control"] or slot["report"] or slot["verdict"]}


def seen_keys(slot: dict) -> list[str]:
    """What of v1's read a run shows: its forms of the new forms, its control, its report and the verdict (its control forms show no outcome)."""
    keys = [f["key"] for n, f in slot["forms"].items() if n in NEW_FORMS]
    return sorted(keys + [k for k in ((slot["control"] or {}).get("key"), slot["report"], slot["verdict"]) if k])


def complete_v1(slot: dict) -> bool:
    """A complete first v1 read: every form, its passed control, one code digest, one rule and one environment among them."""
    if set(slot["forms"]) != set(FORMS) or not slot["control"] or not slot["control"]["reproduced"]:
        return False
    records = [*slot["forms"].values(), slot["control"]]
    return all(len({json.dumps(r[k], sort_keys=True) for r in records}) == 1 for k in ("code_digest", "rule_sha256", "environment"))


def first_forms(runs: dict) -> dict:
    """Each new form's first stored v1 read: the earliest run holding it (runs are UTC stamps)."""
    out = {}
    for run in sorted(runs):
        for name, form in runs[run]["forms"].items():
            if name in NEW_FORMS and name not in out:
                out[name] = form
    return out


def check_rerun(store, prefix: str, void_prefix: str, digest: str, cause: str | None, out: Path, place: dict, abandoned=()) -> None:
    """Before a full read. Nothing stands under the prefix outside smoke/, partial/, logs/ and void/, and this code's read was never voided. The first v1 read
    stands: a complete one under partial/ refuses any rerun, cause or not (``recover`` finishes it); a v1 report or verdict without its complete forms refuses
    too. After any void or any seen v1 artifact, a cause is needed, written once to ``out/rerun.json`` (uploaded with the read); with first v1 forms seen, the
    rerun must be of their code and environment, and ``first-forms`` holds it to them. A v1 start marker counts as a seen v1 read: a cause, and the marker's code
    and environment record; a marker whose run has no log may still be running (another pod), so it refuses unless that run is named ``abandoned``. A declared
    job's log counts as seen too."""
    base = prefix.rstrip("/") + "/"
    stray = [k for k in store.list(base) if k[len(base):].split("/", 1)[0] not in KEPT_FOLDERS]
    if stray:
        raise SystemExit(f"{stray[0]} stands outside {', '.join(f'{f}/' for f in KEPT_FOLDERS)}: a read was finished or uploaded here (write-once)")
    check_voids(store, void_prefix, digest)
    if cause is not None and not cause.strip():
        raise SystemExit("--rerun-cause is blank: a rerun records what was wrong and what the new code changes")
    runs = partial_v1(store, base)
    complete = [run for run in sorted(runs) if complete_v1(runs[run])]
    if complete:
        raise SystemExit(f"v1's first read is complete under {base}partial/{complete[0]}/: it stands, and no rerun reads v1 again, cause or not. Finish it with "
                         f"`recover --from partial/{complete[0]}`")
    orphans = [k for slot in runs.values() for k in (slot["report"], slot["verdict"]) if k]
    if orphans:
        raise SystemExit(f"{orphans[0]}: a declared v1 report or verdict stands without its complete forms; nothing can reproduce it, so nothing reads v1 again")
    markers = started_markers(store, base)
    check_abandoned(abandoned, cause)
    running = [m["run"] for m in markers if not m["logged"] and m["run"] not in abandoned]
    if running:
        raise SystemExit(f"v1's read started in run {running[0]} and that run has no log: it may still be running on another pod. Two pods never read v1 at once; "
                         f"if its pod is gone, name it --abandoned-run {running[0]} (with a cause)")
    voided = store.list(void_prefix.rstrip("/") + "/")
    seen = sorted([k for slot in runs.values() for k in seen_keys(slot)] + [m["key"] for m in markers] + declared_logs(store, base))
    if (voided or seen) and not cause:
        raise SystemExit(f"{len(voided)} void markers and {len(seen)} declared v1 artifacts under {base}: a rerun needs --rerun-cause (what was wrong, what the new code changes)")
    first = first_forms(runs)
    other = sorted(n for n, f in first.items() if f["code_digest"] != digest or f["environment"] != place)
    if other:
        raise SystemExit(f"first v1 forms {other[:3]} were read by other code or in another environment record: a rerun after them must be their code in their "
                         "environment record (Python, torch, transformers, tokenizers, GPU), so it can reproduce them")
    moved = [m["key"] for m in markers if m["code_digest"] != digest or m["environment"] != place]
    if moved:
        raise SystemExit(f"{moved[0]}: v1's read started under other code or another environment record; a rerun must be that code in that environment record "
                         "(Python, torch, transformers, tokenizers, GPU)")
    if cause and not (out / "rerun.json").exists():
        P.write_report_once(out / "rerun.json", dict(kind=f"{PROBE}-rerun", cause=cause, voided=voided, declared_v1_seen=seen, first_forms={n: f["key"] for n, f in sorted(first.items())},
                                                     started=[m["key"] for m in markers], abandoned=sorted(abandoned),
                                                     tolerance=dict(nll=FIRST_NLL_TOLERANCE, bleu_places=FIRST_BLEU_PLACES), code_digest=digest, rule_sha256=rule_sha256()))


FINAL_EXCLUDED = ("recover-plan.json", "recovered-from.json")          # a recovery's own notes: kept in partial/ uploads, never final (the verdict records them)


def upload_rank(rel: str) -> tuple:
    """The upload order inside a run: a recovery's mark first (its copies never land unmarked), v1's forms, v1's control, v1's other files, the other
    instruments' forms and controls, builds and plans, then reports, and verdict.json last, as the commit key. A cut leaves incomplete v1 forms (a rerun with
    a cause), or complete ones (recover), never a report without its forms."""
    parts = rel.split("/")
    name = parts[-1]
    if name == "recovered-from.json":
        return (0, rel)
    if "v1" in parts[:-1]:
        return (1 if name.startswith("form-") else 2 if name == "control.json" else 3, rel)
    if any(i in parts[:-1] for i in INSTRUMENT_NAMES[1:]):
        return (4, rel)
    if name == "verdict.json":
        return (7, rel)
    if name.startswith("report-"):
        return (6, rel)
    return (5, rel)


def ordered_uploads(out_dir: Path, prefix: str, final: bool) -> list[tuple[Path, str]]:
    paths = [q for q in Path(out_dir).rglob("*") if q.is_file() and q.suffix in (".json", ".npz") and q.name not in P.UPLOAD_EXCLUDED and ".tmp" not in q.name
             and not (final and q.name in FINAL_EXCLUDED)]
    rels = sorted((str(q.relative_to(out_dir)) for q in paths), key=upload_rank)
    return [(Path(out_dir) / rel, f"{prefix.rstrip('/')}/{rel}") for rel in rels]


def run_upload(args) -> int:
    """Everything under ``--out-dir`` to ``--prefix``, in ``upload_rank`` order. ``--partial``: a failed job's work, keys already stored left alone. Otherwise
    final: ``verdict.json`` must be there and goes last, the commit key; write-once, refused whole if any key exists, or (``--resume``, a recovery's upload)
    keys already stored are skipped if byte-identical and refused whole if any differs."""
    from train_text_to_motion import make_store
    store = make_store(args.store)
    keys = ordered_uploads(Path(args.out_dir), args.prefix, final=not args.partial)
    if not keys:
        if args.partial:
            print(json.dumps(dict(uploaded=0, prefix=args.prefix)), flush=True)
            return 0
        raise SystemExit(f"{args.out_dir}: nothing to upload")
    taken = {k for _, k in keys if store.exists(k)}
    if not args.partial:
        if keys[-1][1] != f"{args.prefix.rstrip('/')}/verdict.json":
            raise SystemExit(f"{args.out_dir}: no verdict.json, the commit key; nothing uploaded")
        if keys[-1][1] in taken:
            raise SystemExit(f"{keys[-1][1]} exists: this read is finished (write-once); nothing uploaded")
        if taken and not args.resume:
            raise SystemExit(f"{sorted(taken)[0]} exists (write-once); nothing uploaded")
        differ = [k for q, k in keys if k in taken and store.get(k) != q.read_bytes()]
        if differ:
            raise SystemExit(f"{differ[0]} stands with other bytes: an interrupted upload is resumed only with identical files; nothing uploaded")
    for q, k in keys:
        if k not in taken:
            store.put(k, q.read_bytes())
    print(json.dumps(dict(uploaded=len(keys) - len(taken), kept=len(taken), prefix=args.prefix)), flush=True)
    return 0


def run_start(args) -> int:
    """Before v1's first new form: the write-once start marker ``started/v1-<digest>-<run>.json`` (code digest, rule, environment record). It refuses if any other
    v1 marker stands that this run's preflight did not see (``rerun.json``): two pods never read v1 at once."""
    from datetime import datetime, timezone
    from train_text_to_motion import make_store
    store = make_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    plan = Path(args.rerun_file)
    known = set(json.loads(plan.read_bytes()).get("started", [])) if plan.exists() else set()
    if not args.run or "-" in args.run or "/" in args.run:
        raise SystemExit(f"--run {args.run}: the job's UTC, without '-' or '/'")
    key = f"{base}started/v1-{code_digest()}-{args.run}.json"
    if store.exists(key):
        raise SystemExit(f"{key} exists (write-once)")
    others = [m["key"] for m in started_markers(store, base) if m["key"] not in known]
    if others:
        raise SystemExit(f"{others[0]}: another v1 read started after this run's preflight; two pods never read v1 at once")
    store.put(key, json.dumps(dict(kind=f"{PROBE}-started", instrument="v1", run=args.run, code_digest=code_digest(), rule_sha256=rule_sha256(), environment=P.environment(),
                                   started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")), indent=1, sort_keys=True).encode())
    others = [m["key"] for m in started_markers(store, base) if m["key"] not in known and m["key"] != key]
    if others:          # two pods that listed at the same moment: both stop
        raise SystemExit(f"{others[0]}: another v1 read started at the same time; two pods never read v1 at once")
    print(json.dumps(dict(started=key)), flush=True)
    return 0


def first_form_gap(first: dict, fresh: dict) -> list[str]:
    """A rerun's v1 form against its first stored read: the same clips and references, every per-clip NLL within 1e-4, corpus BLEU identical to 4 places,
    the same code and environment. Any difference is a miss."""
    name, misses = first.get("form"), []
    if first.get("signs") != fresh.get("signs") or first.get("references") != fresh.get("references"):
        return [f"{name}: other clips or references"]
    a, b = np.asarray(first["nll"], np.float64), np.asarray(fresh["nll"], np.float64)
    if a.shape != b.shape:
        return [f"{name}: NLL of shape {b.shape}, not {a.shape}"]
    gap = float(np.abs(a - b).max(initial=0.))
    if not gap <= FIRST_NLL_TOLERANCE:
        misses.append(f"{name}: per-clip NLL differs by up to {gap:.6g}, over {FIRST_NLL_TOLERANCE}")
    bleu = [round(stored_bleu(r), FIRST_BLEU_PLACES) for r in (first, fresh)]
    if bleu[0] != bleu[1]:
        misses.append(f"{name}: BLEU {bleu[1]} against the first read's {bleu[0]}")
    if first.get("code_digest") != fresh.get("code_digest") or first.get("environment") != fresh.get("environment"):
        misses.append(f"{name}: other code or another environment than the first read's")
    return misses


def run_first_forms(args) -> int:
    """After a rerun's v1 new forms, before its merge: every first stored v1 form (``rerun.json``) must be reproduced (``first_form_gap``); then the first forms
    are the ones used (each fresh one is kept under ``rerun/``). Any miss voids v1's read: status 3, its void marker."""
    from train_text_to_motion import make_store
    out, plan = Path(args.out_dir), Path(args.rerun_file)
    firsts = json.loads(plan.read_bytes()).get("first_forms", {}) if plan.exists() else {}
    if not firsts:
        print(json.dumps(dict(first_forms=0)), flush=True)
        return 0
    store = make_store(args.store)
    rows, misses = {}, []
    for name, key in sorted(firsts.items()):
        raw = store.get(key)
        first, fresh = json.loads(raw), json.loads((out / f"form-{name}.json").read_bytes())
        missed = first_form_gap(first, fresh)
        rows[name] = dict(key=key, sha256=hashlib.sha256(raw).hexdigest(), misses=missed)
        misses += missed
    result = dict(kind=f"{PROBE}-first-forms", forms=rows, misses=misses, reproduced=not misses, code_digest=code_digest(), rule_sha256=rule_sha256(),
                  tolerance=dict(nll=FIRST_NLL_TOLERANCE, bleu_places=FIRST_BLEU_PLACES))
    P.write_report_once(out / "first-forms.json", result)
    if misses:
        key = f"{args.void_prefix.rstrip('/')}/v1-{code_digest()}.json"
        if not store.exists(key):
            store.put(key, json.dumps(dict(kind=f"{PROBE}-void", instrument="v1", code_digest=code_digest(), environment=P.environment(), first_forms=result), indent=1, sort_keys=True, default=str).encode())
        print(f"ALERT v1's rerun does not reproduce its first stored forms ({len(misses)} misses, in first-forms.json). Its read is void: no retry", flush=True)
        return 3
    for name, key in sorted(firsts.items()):
        here = out / f"form-{name}.json"
        (out / "rerun").mkdir(exist_ok=True)
        here.replace(out / "rerun" / here.name)
        here.write_bytes(store.get(key))
    print(json.dumps(dict(first_forms=len(firsts), reproduced=True)), flush=True)
    return 0


def recover_source(store, prefix: str, source: str) -> tuple[str, dict]:
    """The earliest run under ``partial/`` whose v1 read is complete, of this code and rule: (its d20 folder, its v1 artifacts). A recovery's copies are never one."""
    base = prefix.rstrip("/") + "/"
    parts = source.strip("/").split("/")
    if len(parts) != 2 or parts[0] != "partial":
        raise SystemExit(f"--from {source}: partial/<UTC>")
    runs = partial_v1(store, base)
    slot = runs.get(parts[1])
    if slot is None or not complete_v1(slot):
        raise SystemExit(f"{base}{source}: no complete declared v1 read (every form and its passed control, one code, rule and environment)")
    earliest = min(run for run in runs if complete_v1(runs[run]))
    if parts[1] != earliest:
        raise SystemExit(f"{base}{source}: not the earliest complete v1 read (partial/{earliest}); only the first v1 read stands")
    if slot["control"]["code_digest"] != code_digest() or slot["control"]["rule_sha256"] != rule_sha256():
        raise SystemExit(f"{base}{source}: v1 was read by other code or under another rule; recover with that code")
    return f"{base}{source.strip('/')}/d20", slot


def instrument_status(store, base: str, name: str, digest: str, rule: str) -> tuple[str, str | None]:
    """How a recovery treats the parent or the mirror, from every partial run (a recovery's copied reports aside) and this code's void marker:
    ('reuse', key) for its earliest report if that report stands (declared, this code and rule, its control passed, no alert); ('failed', None) if that report
    is alerted or otherwise not standing, or if any of its forms or controls stand without a report; ('void', None) for its void marker or a missed control;
    ('missing', None) only when it has no artifact of any kind: only then is it read fresh."""
    root, copies = f"{base}partial/", recovered_runs(store, base)
    reports, other, missed = [], [], False
    for key in store.list(root):
        parts = key[len(root):].split("/")
        if len(parts) < 3 or parts[1] != "d20":
            continue
        rest = "/".join(parts[2:])
        if rest == f"report-{name}.json":
            if rest not in copies.get(parts[0], ()):
                reports.append(key)
        elif rest.startswith(f"{name}/"):
            other.append(key)
            if rest == f"{name}/control.json" and body_of(store, key).get("reproduced") is not True:
                missed = True
    if store.exists(f"{base}void/{name}-{digest}.json") or missed:
        return "void", None
    if reports:
        key = min(reports)
        body = body_of(store, key)
        standing = body.get("declared_read") is True and body.get("code_digest") == digest and body.get("rule_sha256") == rule and not body.get("alerts") \
            and (body.get("control") or {}).get("reproduced") is True
        return ("reuse", key) if standing else ("failed", None)
    return ("failed", None) if other else ("missing", None)


def resumable_top(store, base: str, source: str) -> str | None:
    """Keys under the prefix outside the kept folders, with no verdict.json: an interrupted final upload. Recovery continues only if every one of them is
    byte-identical to the same file in one partial run (its source run, or a recovery's run from that source); that run, or None if there are none."""
    top = [k for k in store.list(base) if k[len(base):].split("/", 1)[0] not in KEPT_FOLDERS]
    if not top:
        return None
    root = f"{base}partial/"
    runs = sorted({k[len(root):].split("/", 1)[0] for k in store.list(root)})
    want = source.strip("/").split("/")[-1]
    for run in runs:
        mark = f"{root}{run}/d20/recovered-from.json"
        if run != want and not (store.exists(mark) and body_of(store, mark).get("source") == source.strip("/")):
            continue
        if all(store.exists(f"{root}{run}/d20/{k[len(base):]}") and store.get(f"{root}{run}/d20/{k[len(base):]}") == store.get(k) for k in top):
            return run
    raise SystemExit(f"{top[0]} stands outside {', '.join(f'{f}/' for f in KEPT_FOLDERS)} and no partial run of {source} holds every such key byte for byte: "
                     "nothing finishes here (write-once); a new declaration under a new prefix does")


def run_recover(args) -> int:
    """Finish a read whose first v1 read is complete under ``partial/<UTC>/`` (the earliest such run), without reading v1 again. ``--plan``: the declared rule,
    nothing final standing, then v1's stored forms and control copied to ``--out-dir`` (with ``recovered-from.json``, so a failed recovery's upload is never a
    source), and each of the parent and the mirror by ``instrument_status``: its first standing report reused, carried void or failed, or (no artifact at all)
    named in ``--missing-file`` for the job to read fresh. Then (no ``--plan``): v1's merge from its stored forms in their own environment record, its check,
    and the verdict, written once with its source."""
    from train_text_to_motion import make_store
    P.check_pins()
    rule = check_declared(args.declared_sha)
    store = make_store(args.store)
    out = Path(args.out_dir)
    base = args.prefix.rstrip("/") + "/"
    if store.exists(args.final_key):
        raise SystemExit(f"{args.final_key} exists: this read is finished (write-once)")
    root, slot = recover_source(store, args.prefix, args.source)
    resumes = resumable_top(store, base, args.source)
    if args.plan:
        if (out / "v1").exists() or (out / "recovered-from.json").exists():
            raise SystemExit(f"{out}: a recovery starts in a fresh --out-dir")
        if not args.run or "-" in args.run or "/" in args.run:
            raise SystemExit(f"--run {args.run}: a recovery's plan needs the job's UTC, without '-' or '/'")
        abandoned = tuple(args.abandoned_run or ())
        check_abandoned(abandoned, args.cause)
        running = [m["run"] for m in started_markers(store, base, "recover") if not m["logged"] and m["run"] not in abandoned]
        if running:
            raise SystemExit(f"a recovery started in run {running[0]} and that run has no log: it may still be running on another pod. If its pod is gone, "
                             f"name it --abandoned-run {running[0]} with a --cause that records 'pod <id>'")
        marker = f"{base}started/recover-{code_digest()}-{args.run}.json"
        if store.exists(marker):
            raise SystemExit(f"{marker} exists (write-once)")
        store.put(marker, json.dumps(dict(kind=f"{PROBE}-recover-started", run=args.run, source=args.source, resumes=resumes, abandoned=sorted(abandoned), cause=args.cause,
                                          code_digest=code_digest(), rule_sha256=rule, environment=P.environment()), indent=1, sort_keys=True).encode())
        status = {name: instrument_status(store, base, name, code_digest(), rule) for name in INSTRUMENT_NAMES[1:]}
        copied = [f"v1/{key.rsplit('/', 1)[1]}" for key in [*(f["key"] for f in slot["forms"].values()), slot["control"]["key"]]] \
            + [f"report-{n}.json" for n, (st, _) in status.items() if st == "reuse"]
        P.write_report_once(out / "recovered-from.json", dict(kind=f"{PROBE}-recovered-from", source=args.source, copied=sorted(copied), code_digest=code_digest(), rule_sha256=rule))
        for key in [*(f["key"] for f in slot["forms"].values()), slot["control"]["key"]]:
            path = out / "v1" / key.rsplit("/", 1)[1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(store.get(key))
        for name, (st, key) in status.items():
            if st == "reuse":
                (out / f"report-{name}.json").write_bytes(store.get(key))
        for key in store.list(f"{root}/build/"):
            path = out / "build" / key.rsplit("/", 1)[1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(store.get(key))
        plan = dict(source=args.source, resumes=resumes, marker=marker, status={n: st for n, (st, _) in status.items()}, reused={n: k for n, (st, k) in status.items() if st == "reuse"},
                    void=[n for n, (st, _) in status.items() if st == "void"], failed=[n for n, (st, _) in status.items() if st == "failed"],
                    missing=[n for n, (st, _) in status.items() if st == "missing"])
        P.write_report_once(out / "recover-plan.json", plan)
        Path(args.missing_file).write_text("".join(f"{n}\n" for n in plan["missing"]))
        print(json.dumps(dict(recover="planned", source=args.source, v1_forms=len(slot["forms"]), status=plan["status"])), flush=True)
        return 0
    plan = json.loads((out / "recover-plan.json").read_bytes())
    if plan["source"] != args.source:
        raise SystemExit(f"{out}/recover-plan.json is of {plan['source']}, not {args.source}")
    fresh_void, fresh_failed = [v for v in args.void or [] if v], [v for v in args.failed or [] if v]
    if any(n not in plan["missing"] for n in fresh_void + fresh_failed):
        raise SystemExit(f"--void {fresh_void} --failed {fresh_failed}: only an instrument read fresh here can be named")
    for name in INSTRUMENT_NAMES[1:]:
        if (out / f"report-{name}.json").exists() and name not in plan["missing"] and name not in plan["reused"]:
            raise SystemExit(f"{out}/report-{name}.json: {name} is {plan['status'][name]}; it is never read again")
    place = slot["control"]["environment"]
    status = merge_instrument(out / "v1", "v1", out / "report-v1.json", place)
    if status or check_report(out / "report-v1.json"):
        raise SystemExit("v1's recovered report does not pass its check")
    reports = [out / f"report-{n}.json" for n in INSTRUMENT_NAMES if (out / f"report-{n}.json").exists()]
    builds = sorted(str(p) for folder in ("build", "build-fresh") for p in (out / folder).glob("*.json"))      # the first run's builds and any fresh ones
    source = dict(recovered=dict(source=args.source, v1_control=slot["control"]["key"], v1_forms={n: f["key"] for n, f in sorted(slot["forms"].items())},
                                 instruments=plan["status"], reused=plan["reused"], note="v1 was not read again: its first complete read stands"))
    return write_verdict([str(p) for p in reports], plan["void"] + fresh_void, plan["failed"] + fresh_failed, builds, out / "verdict.json", source)


def run_preflight(args) -> int:
    from train_text_to_motion import make_store
    P.check_pins()
    rule = check_declared(args.declared_sha)
    store = make_store(args.store)
    if store.exists(args.final_key):
        raise SystemExit(f"{args.final_key} exists: this read is finished (write-once)")
    check_rerun(store, args.prefix, args.void_prefix, code_digest(), args.rerun_cause, Path(args.out_dir), P.environment(), tuple(args.abandoned_run or ()))
    print(json.dumps(dict(preflight="clear", code_digest=code_digest(), rule_sha256=rule)), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    sc = sub.add_parser("stored-check", help="local, read-only: every pin and stored figure")
    sc.add_argument("--store", default="r2")
    inputs = sub.add_parser("inputs", help="the GPU type, the pins and the stage-2 model, before any spend")
    inputs.add_argument("--store", default="r2")
    inputs.add_argument("--expect-gpu", help="underscores for spaces; another type stops the job")
    inputs.add_argument("--model-file", required=True)
    pre = sub.add_parser("preflight")
    pre.add_argument("--store", default="r2")
    pre.add_argument("--final-key", required=True)
    pre.add_argument("--void-prefix", required=True)
    pre.add_argument("--declared-sha", required=True)
    pre.add_argument("--prefix", required=True, help="the read's prefix: nothing may stand under it outside smoke/, partial/, logs/ and void/")
    pre.add_argument("--out-dir", required=True, help="where a rerun's cause is written once (uploaded with the read)")
    pre.add_argument("--rerun-cause", help="after a void or any seen v1 read (partial/ artifacts, a start marker, a declared job's log): what was wrong, what changes")
    pre.add_argument("--abandoned-run", nargs="*", help="runs whose v1 start marker has no log because their pod is gone")
    start = sub.add_parser("start", help="v1's write-once start marker, before its first new form")
    start.add_argument("--store", default="r2")
    start.add_argument("--prefix", required=True)
    start.add_argument("--run", required=True)
    start.add_argument("--rerun-file", required=True)
    build = sub.add_parser("build", help="states on local disk only; an index and a summary")
    build.add_argument("--store", default="r2")
    build.add_argument("--part", required=True, choices=PARTS)
    build.add_argument("--draw", type=int)
    build.add_argument("--model-file")
    build.add_argument("--built", required=True)
    build.add_argument("--summary-file", required=True)
    build.add_argument("--void-prefix")
    build.add_argument("--smoke-train", type=int, default=0)
    build.add_argument("--device", default="cpu")
    build.add_argument("--threads", type=int, default=1)
    read = sub.add_parser("read")
    read.add_argument("--store", default="r2")
    read.add_argument("--instrument", required=True, choices=INSTRUMENT_NAMES)
    read.add_argument("--forms", required=True, help="control, new, or a comma list")
    read.add_argument("--built", required=True)
    read.add_argument("--out-dir", required=True)
    read.add_argument("--resume", action="store_true")
    read.add_argument("--smoke-train", type=int, default=0)
    read.add_argument("--nll-group", type=int, default=4)
    read.add_argument("--instrument-cache")
    read.add_argument("--device", default="cpu")
    read.add_argument("--threads", type=int, default=1)
    control = sub.add_parser("control")
    control.add_argument("--store", default="r2")
    control.add_argument("--instrument", required=True, choices=INSTRUMENT_NAMES)
    control.add_argument("--out-dir", required=True)
    control.add_argument("--void-prefix", required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--instrument", required=True, choices=INSTRUMENT_NAMES)
    merge.add_argument("--out-dir", required=True)
    merge.add_argument("--output-file", required=True)
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--reports", nargs="*")
    verdict.add_argument("--void", nargs="*", help="instruments whose control failed: reported void")
    verdict.add_argument("--failed", nargs="*", help="instruments whose read failed otherwise: reported failed")
    verdict.add_argument("--builds", nargs="*", help="the builds' summaries: their non-gating notes are carried")
    verdict.add_argument("--output-file", required=True)
    check = sub.add_parser("check")
    check.add_argument("--report", required=True)
    upload = sub.add_parser("upload")
    upload.add_argument("--store", default="r2")
    upload.add_argument("--out-dir", required=True)
    upload.add_argument("--prefix", required=True)
    upload.add_argument("--partial", action="store_true")
    upload.add_argument("--resume", action="store_true", help="a recovery's final upload: keys already stored skipped if byte-identical, refused if any differs")
    first = sub.add_parser("first-forms", help="a rerun's v1 against its first stored forms; the first forms are used")
    first.add_argument("--store", default="r2")
    first.add_argument("--out-dir", required=True)
    first.add_argument("--rerun-file", required=True)
    first.add_argument("--void-prefix", required=True)
    rec = sub.add_parser("recover", help="finish a read whose first v1 read is complete under partial/<UTC>/, without reading v1 again")
    rec.add_argument("--store", default="r2")
    rec.add_argument("--from", dest="source", required=True, help="partial/<UTC>")
    rec.add_argument("--prefix", required=True)
    rec.add_argument("--final-key", required=True)
    rec.add_argument("--declared-sha", required=True)
    rec.add_argument("--out-dir", required=True)
    rec.add_argument("--plan", action="store_true")
    rec.add_argument("--missing-file")
    rec.add_argument("--void", nargs="*")
    rec.add_argument("--failed", nargs="*")
    rec.add_argument("--run", help="this job's UTC: the recovery's write-once marker started/recover-<digest>-<run>.json (--plan)")
    rec.add_argument("--abandoned-run", nargs="*", help="recoveries whose marker has no log because their pod is gone (verified; --cause records 'pod <id>')")
    rec.add_argument("--cause", help="why the named runs are abandoned, with each one's pod id")
    log = sub.add_parser("upload-log")
    log.add_argument("--store", default="r2")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"stored-check": run_stored_check, "inputs": run_inputs, "preflight": run_preflight, "build": run_build, "read": run_read, "control": run_control,
            "merge": run_merge, "verdict": run_verdict, "check": run_check, "first-forms": run_first_forms, "recover": run_recover, "start": run_start, "upload": run_upload, "upload-log": W.run_upload_log}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
