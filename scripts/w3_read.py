"""W3 read: does real D20 with SignAvatars' hands read like two-view or like monocular, on v1, its parent and the mirror? Report only: nothing trains, no generated form is read, and nothing here moves M1.

**The rule is ``reports/w3_read_rule.md``** (drafted as ``reports/w3_read_rule_DRAFT.md``). A declared read refuses to start unless that file exists, says nothing of a draft, and its SHA-256 is the one the job is given (``W3_DECLARED``). The reading, the categories and what each leads to are fixed there, before any read; this code computes them (``category``, ``instrument_verdict``, ``leads``) and changes none of them.

**Forms**, each instrument on the same clips (D20's 500 sentences, each at its own true length, as the stored path reads were), the body always the monocular path's:
- anchors: ``real_two_view``, ``blank`` (the two-view clip's length), ``real_monocular``, ``nearest_two_view``, ``nearest_monocular``, built exactly as ``symmetric_ft.build_form`` built them for the mirror and ``path_read`` for v1;
- ``real_signavatars``: the monocular state with SignAvatars' fingers (``signavatars.signavatars_state``, smoothed stream), conformed and at 24 fps as ``path_read.load_clip`` conforms a monocular clip;
- ``nearest_signavatars``: that state nearest-filled (``tok_v1.cap_form("v0_nearest_fill")``), the marks-free form the primary measure rests on;
- controls: ``real_signavatars_monocular_thumb`` (the thumb, which SignAvatars' fit holds almost still, from monocular) and ``real_signavatars_unsmoothed`` (the per-frame fit: the calm-finger control);
- optional (``--wrist``): ``real_signavatars_wrist``, SignAvatars' palm against the monocular forearm.

**Inputs, pinned.** SignAvatars' pickles are read by exact zip member and held to the 500 SHA-256 values of ``scripts/w3/signavatars_d20_sha256.json`` (itself pinned here); the SMPL-X model by exact member of its zip and its SHA-256. Conversion runs in the job (``convert``) onto the pod's local disk, outside every uploaded folder: **no converted state is written to R2.** Nothing reads C20, the reserve or How2Sign test: the list is ``s2_lib``'s D20 (or a smoke's c02 train clips), and ``path_read``'s lookup refuses c00 and any other partition.

**Controls, per instrument, before any SignAvatars form is read** (``control``; a miss voids that instrument's read, status 3):
- v1: real two-view and blank against the pinned canary (``tok_probes.canary_read``), and real monocular 2.849, nearest two-view 4.621 and nearest monocular 2.653 BLEU within 0.05 (the path read);
- parent: real two-view 2.130, nearest two-view 2.207 and blank 1.058 BLEU within 0.05 (``parent_comp.PLAN``);
- mirror: its five anchors against its stored report's values and stored forms, by full hashes (``parent_controls.mirror_misses``).

    python scripts/w3_read.py preflight --out-dir W --final-key K --void-prefix V --declared-sha SHA
    python scripts/w3_read.py convert --sa-dir W/sa [--smoke-train 5]
    python scripts/w3_read.py read --instrument v1 --forms anchors --sa-dir W/sa --out-dir W/v1
    python scripts/w3_read.py control --instrument v1 --out-dir W/v1 --void-prefix V
    python scripts/w3_read.py read --instrument v1 --forms signavatars --sa-dir W/sa --out-dir W/v1 --resume
    python scripts/w3_read.py merge --instrument v1 --out-dir W/v1 --output-file W/report-v1.json
    python scripts/w3_read.py verdict --reports W/report-v1.json W/report-parent.json W/report-mirror.json --output-file W/verdict.json

The job is ``runpod/fleet/w3_read.sh``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import functools
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import parent_comp as C  # noqa: E402
import parent_controls as PC  # noqa: E402
import path_read as R  # noqa: E402
import s2_lib as L  # noqa: E402
import symmetric_ft as SYM  # noqa: E402
import third_path as TP  # noqa: E402
import tok_probes as P  # noqa: E402
import tok_v1 as T  # noqa: E402
from signtranslator.eval import provenance, s0_metrics as M  # noqa: E402

PROBE = "w3-read"
JOB_FILE = "runpod/fleet/w3_read.sh"
PREFIX = f"{L.O}/round20/w3-read"
RULE = ROOT / "reports" / "w3_read_rule.md"
FPS = R.FPS
SA_PINS = ROOT / "scripts" / "w3" / "signavatars_d20_sha256.json"
SA_PINS_SHA = "1c8e8859d56e8ccb9dfd6e7b11a5a63b376aa1dd04fe6ffd5d685d2d45aa3ecd"
SMPLX_ZIP = "acquisition/2026-10-30-v1/smplx-v1.1/files/models_smplx_v1_1.zip"
SMPLX_ZIP_SIZE = 870108517
SMPLX_MEMBER = "models/smplx/SMPLX_NEUTRAL.npz"
SMPLX_SHA = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
SMPLX_CEILING = 200 * 2 ** 20
INSTRUMENT_NAMES = ("v1", "parent", "mirror")
ANCHORS = ("real_two_view", "blank", "real_monocular", "nearest_two_view", "nearest_monocular")
VARIANTS = dict(real_signavatars=dict(stream="smplx", thumb="signavatars", wrist=False),
                real_signavatars_monocular_thumb=dict(stream="smplx", thumb="monocular", wrist=False),
                real_signavatars_unsmoothed=dict(stream="unsmooth_smplx", thumb="signavatars", wrist=False),
                real_signavatars_wrist=dict(stream="smplx", thumb="signavatars", wrist=True))
SA_FORMS = ("real_signavatars", "nearest_signavatars", "real_signavatars_monocular_thumb", "real_signavatars_unsmoothed")
WRIST_FORM = "real_signavatars_wrist"
FORMS = ANCHORS + SA_FORMS + (WRIST_FORM,)
CANDIDATES = C.CANDIDATES
CONTROL_BLEU = dict(v1=dict(real_monocular=2.849, nearest_two_view=4.621, nearest_monocular=2.653),
                    parent=dict(real_two_view=C.PLAN["real_bleu"], nearest_two_view=C.PLAN["nearest_bleu"], blank=C.PLAN["blank_bleu"]))
MIRROR_CONTROL = ("real_two_view", "real_monocular", "nearest_two_view", "nearest_monocular", "blank")
BLEU_TOLERANCE = P.CANARY["bleu_tolerance"]
BOOT = 2000
# The categories, fixed in the rule before any read: the SignAvatars form's position between the monocular form (0) and
# the two-view form (1) of the same kind, on one instrument and one metric, with a paired 95% bootstrap interval.
TWO_VIEW_LIKE, MONOCULAR_LIKE = 2 / 3, 1 / 3
PAIRS = dict(marks_free=("nearest_signavatars", "nearest_monocular", "nearest_two_view"),
             marked=("real_signavatars", "real_monocular", "real_two_view"))
CONTROLS = dict(thumb="real_signavatars_monocular_thumb", calm_fingers="real_signavatars_unsmoothed", wrist=WRIST_FORM)
METRICS = ("bleu", "likelihood_minus_blank")
SHARED_FLOOR = 475
NOT_DECIDED = "report only: the categories are the declared rule's, computed here; nothing trains and no target moves"


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    try:
        return provenance.code_digest(extra_files=(JOB_FILE,))
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


# ---- the declared rule -------------------------------------------------------------------------------------------------------

def check_declared(sha: str | None, *, rule: Path = RULE) -> str:
    """The declared rule's hash, or refuse: the file must exist, must not be a draft, and must be exactly ``sha``."""
    if not sha:
        raise SystemExit("no declared rule: set W3_DECLARED to the SHA-256 of reports/w3_read_rule.md")
    if not rule.exists():
        raise SystemExit(f"{rule} does not exist: the rule is not declared")
    raw = rule.read_bytes()
    if b"DRAFT" in raw.upper()[:4000]:
        raise SystemExit(f"{rule} still reads as a draft")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != sha:
        raise SystemExit(f"{rule} has SHA-256 {digest}, not the declared {sha}")
    return digest


# ---- pinned inputs -----------------------------------------------------------------------------------------------------------

def sa_pins() -> dict:
    raw = SA_PINS.read_bytes()
    P.check_sha(raw, SA_PINS_SHA, str(SA_PINS))
    pins = json.loads(raw)
    if pins.get("d20_sha256") != L.D20_SHA or len(pins["members"]) != L.D20_CLIPS:
        raise SystemExit(f"{SA_PINS}: not this D20's {L.D20_CLIPS} pins")
    return {sign: row["sha256"] for sign, row in pins["members"].items()}


def zip_member(store, key: str, size: int, member: str, ceiling: int) -> bytes:
    """One member of a zip on the store, by exact name, the zip checked by size; ranged reads on R2."""
    if hasattr(store, "s3"):
        handle = TP.RangeFile(store, key)
        have, stream = handle.size, io.BufferedReader(handle, buffer_size=2 ** 20)
    else:
        path = Path(store.root) / key
        have, stream = path.stat().st_size, path.open("rb")
    with stream:
        if have != size:
            raise SystemExit(f"{key}: {have} bytes, expected {size}")
        with zipfile.ZipFile(stream) as archive:
            info = archive.getinfo(member)
            if info.file_size > ceiling:
                raise SystemExit(f"{key}:{member}: {info.file_size} bytes, over {ceiling}")
            return archive.read(info)


def load_model(store, work: Path):
    """SMPL-X v1.1 neutral, by exact member and hash, kept on local disk only (licensed: never uploaded)."""
    from signtranslator.data_engineering.signavatars import SmplxHandModel
    path = work / "smplx" / "SMPLX_NEUTRAL.npz"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != SMPLX_SHA:
        raw = zip_member(store, SMPLX_ZIP, SMPLX_ZIP_SIZE, SMPLX_MEMBER, SMPLX_CEILING)
        P.check_sha(raw, SMPLX_SHA, f"{SMPLX_ZIP}:{SMPLX_MEMBER}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return SmplxHandModel.from_npz(path, expected_sha256=SMPLX_SHA)


# ---- conversion (local only) -------------------------------------------------------------------------------------------------

def variants_wanted(wrist: bool) -> tuple[str, ...]:
    return tuple(v for v in VARIANTS if wrist or v != WRIST_FORM)


def convert_clip(raw_state, clip, model, variants) -> dict:
    """{variant: (state, report)} of one clip; ``signavatars_state`` refusing stops the job."""
    from signtranslator.data_engineering.signavatars import signavatars_state
    return {v: signavatars_state(raw_state, clip, model, **VARIANTS[v]) for v in variants}


def run_convert(args) -> int:
    """Every listed clip's SignAvatars states onto ``--sa-dir`` (local disk: the job never uploads it), with a hash index."""
    from evaluate_text_to_motion import load_state
    from signtranslator.data_engineering.signavatars import read_clip
    from train_text_to_motion import make_store
    P.check_pins()
    R.check_smoke(args.smoke_train)
    store = make_store(args.store)
    sa_dir = Path(args.sa_dir)
    index_path = sa_dir / "index.json"
    if index_path.exists():
        raise SystemExit(f"{index_path} exists (write-once)")
    records, declared, described = L.open_read_list(store, args.smoke_train)
    R.check_lookup_records(records, declared)
    found, lost = R.match_monocular(records, R.monocular_rows(store, [r["sign"] for r in records]), declared)
    pins = sa_pins() if declared else {}
    if declared and (lost or len(found) != len(records)):
        raise SystemExit(f"{len(lost)} D20 clips have no monocular state: every form must read the same clips")
    model = load_model(store, sa_dir)
    variants = variants_wanted(args.wrist)
    index = dict(kind=f"{PROBE}-signavatars-local", declared_read=declared, list=described, code_digest=code_digest(), model_sha256=model.sha256, variants=list(variants), clips={}, lost=lost, local_only=True)
    with TP.open_zip(store) as archive:
        for item in found:
            sign = item["sign"]
            raw = TP.read_member(archive, sign)
            if raw is None:
                if declared:
                    raise SystemExit(f"{sign}: no SignAvatars member, though D20 is pinned whole")
                index["lost"].append(R.lost_clip(sign, "no_signavatars_member"))
                continue
            clip = read_clip(raw, expected_sha256=pins.get(sign))
            state = load_state(store, item["state_key"], item["state_sha256"])
            row = dict(sign=sign, index=item["index"], member_sha256=clip.sha256, monocular_sha256=item["state_sha256"], states={}, reports={})
            for variant, (sa_state, report) in convert_clip(state, clip, model, variants).items():
                path = sa_dir / variant / f"{sign}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    path.unlink()                      # a resumed conversion rewrites its own local scratch
                row["states"][variant] = sa_state.save(path)
                row["reports"][variant] = report
            index["clips"][sign] = row
    P.write_report_once(index_path, index)
    print(json.dumps(dict(converted=len(index["clips"]), lost=len(index["lost"]), variants=list(variants), declared_read=declared)), flush=True)
    return 0


def load_sa_index(sa_dir: Path, declared: bool) -> dict:
    index = json.loads((Path(sa_dir) / "index.json").read_bytes())
    if index.get("declared_read") != declared or index.get("model_sha256") != SMPLX_SHA:
        raise SystemExit(f"{sa_dir}/index.json: another list or another model")
    return index


def sa_states(sa_dir: Path, index: dict, records, refs, template, variant: str) -> tuple[list[int], list]:
    """(record indices, states) of one variant, conformed to the template and at 24 fps, as ``path_read.load_clip`` conforms a monocular clip; each clip's layout must be its two-view clip's."""
    from evaluate_text_to_motion import at_rate
    from signtranslator.data.layout_adapter import conform
    from signtranslator.pose.multichannel import MultichannelMotion
    kept, states = [], []
    for i, record in enumerate(records):
        row = index["clips"].get(record["sign"])
        if row is None:
            continue
        if variant not in row["states"]:
            raise SystemExit(f"{record['sign']}: no {variant} state converted (convert with --wrist for the wrist form)")
        state = MultichannelMotion.load(Path(sa_dir) / variant / f"{record['sign']}.npz", expected_sha256=row["states"][variant])
        try:
            conformed = at_rate(conform(state, template), FPS)
        except (ValueError, KeyError) as error:
            raise SystemExit(f"{record['sign']}: conform refused its {variant} state: {error}") from error
        if R.layout_of(conformed) != R.layout_of(refs[i]):
            raise SystemExit(f"{record['sign']}: {variant}, conformed, is not in its two-view clip's layout")
        kept.append(i)
        states.append(conformed)
    return kept, states


# ---- reads ---------------------------------------------------------------------------------------------------------------------

def form_names(which: str, wrist: bool) -> list[str]:
    if which == "anchors":
        return list(ANCHORS)
    if which == "signavatars":
        return list(SA_FORMS) + ([WRIST_FORM] if wrist else [])
    names = [f for f in which.split(",") if f]
    unknown = [f for f in names if f not in FORMS]
    if unknown:
        raise SystemExit(f"unknown forms {unknown}")
    return names


def build_sa_form(name: str, sa_dir: Path, index: dict, records, refs, template, tokenizer) -> tuple[list[int], list, list]:
    variant = "real_signavatars" if name == "nearest_signavatars" else name
    kept, states = sa_states(sa_dir, index, records, refs, template, variant)
    if name == "nearest_signavatars":
        return kept, [T.cap_form("v0_nearest_fill", s, tokenizer) for s in states], states
    return kept, states, states


def passed_control(out_dir: Path, instrument: str) -> dict:
    control = R.passed_control(out_dir, code_digest(), P.environment())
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
    names = form_names(args.forms, args.wrist)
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
    if declared and any(n not in ANCHORS for n in names):
        passed_control(out_dir, args.instrument)
    texts, signs, groups = [r["text"] for r in records], [r["sign"] for r in records], [r["signer_component"] for r in records]
    refs = L.load_states(store, records)
    clips, template, index = [], None, None
    if any(n in ("real_monocular", "nearest_monocular") for n in names):
        clips, lost, template = R.open_monocular(store, records, refs, declared)
        if declared and lost:
            raise SystemExit(f"{len(lost)} D20 clips have no monocular state")
    if any(n not in ANCHORS for n in names):
        template = template or R.load_template(store)
        index = load_sa_index(Path(args.sa_dir), declared)
    tokenizer = L.load_tokenizer(store) if any(n.startswith("nearest") for n in names) else None
    candidates = M.retrieval_candidates(len(texts), CANDIDATES, seed=0)
    reader = PC.load_instrument(args.instrument, store, args)
    for name in names:
        started = time.time()
        if name in ANCHORS:
            kept, states, masks = SYM.build_form(name, refs, clips, tokenizer)
        else:
            kept, states, masks = build_sa_form(name, Path(args.sa_dir), index, records, refs, template, tokenizer)
        if declared and len(kept) != len(records):
            raise SystemExit(f"{name}: {len(kept)} of {len(records)} D20 clips; every form reads every clip")
        built = time.time()
        raw = reader.read(states, texts, candidates[kept], group=args.nll_group)
        validity = [R.part_validity(s) for s in states]
        report = dict(kind=f"{PROBE}-form", report_only=True, form=name, instrument_name=args.instrument, declared_read=declared, list=described, code_digest=digest, environment=place, instrument=reader.info,
                      signs=[signs[i] for i in kept], groups=[groups[i] for i in kept], references=[texts[i] for i in kept], hypotheses=raw["hypotheses"], nll=np.round(raw["nll"], 5).tolist(),
                      seconds_over_reference=[round(len(s.timestamps) / max(len(refs[i].timestamps), 1), 5) for s, i in zip(states, kept)], valid_frame_share=[R.valid_frame_share(s) for s in states],
                      part_validity={part: [v[part] for v in validity] for part in R.PARTS}, hands=P.hand_statistics(states, masks),
                      build_seconds=round(built - started, 2), read_seconds=round(time.time() - built, 2), peak_rss_bytes=P.peak_rss_bytes(), gpu_peak_reserved_bytes=P.gpu_peak_reserved_bytes())
        P.write_report_once(out_dir / f"form-{name}.json", report)
        print(json.dumps({f"{args.instrument}:{name}": dict(clips=len(kept), bleu=M.bleu_ci_fast(raw["hypotheses"], report["references"])[0], read_seconds=report["read_seconds"])}), flush=True)
        del states, raw
    return 0


# ---- controls ------------------------------------------------------------------------------------------------------------------

def bleu_misses(reads: dict, values: dict) -> tuple[dict, list[str]]:
    rows, misses = {}, []
    for name, value in values.items():
        bleu = M.bleu_ci_fast(reads[name]["hypotheses"], reads[name]["references"])[0]
        rows[name] = dict(bleu=bleu, stored_bleu=value, bleu_gap=round(abs(bleu - value), 4))
        if rows[name]["bleu_gap"] > BLEU_TOLERANCE:
            misses.append(f"{name} reads BLEU {bleu}, not the stored {value}")
    return rows, misses


def run_control(args) -> int:
    """Exit 3, voiding this instrument's read, unless its anchors reproduce their stored reads. A smoke compares nothing and says so."""
    from train_text_to_motion import make_store
    P.check_pins()
    PC.check_instrument(args.instrument)
    out = Path(args.out_dir)
    store = make_store(args.store)
    reads = {n: json.loads((out / f"form-{n}.json").read_bytes()) for n in ANCHORS}
    if not reads["real_two_view"]["declared_read"]:
        result = dict(instrument=args.instrument, control="not applicable: a smoke reads train clips; nothing compared", reproduced=True, smoke=True, code_digest=code_digest(), environment=P.environment())
        if not (out / "control.json").exists():
            P.write_report_once(out / "control.json", result)
        print(json.dumps(result), flush=True)
        return 0
    digest, place = P.check_same_run(reads, f"{args.instrument}'s anchors")
    if args.instrument == "v1":
        raw = store.get(P.CANARY_REPORT)
        P.check_sha(raw, P.CANARY_REPORT_SHA, P.CANARY_REPORT)
        try:
            canary = P.canary_read(dict(real=reads["real_two_view"], blank=reads["blank"]), json.loads(raw))
        except SystemExit as error:
            canary = dict(misses=[str(error)])
        rows, misses = bleu_misses(reads, CONTROL_BLEU["v1"])
        rows, misses = dict(rows, canary=canary), canary["misses"] + misses
    elif args.instrument == "parent":
        rows, misses = bleu_misses(reads, CONTROL_BLEU["parent"])
    else:
        report = PC.load_mirror_report(store)
        rows, misses = {}, []
        for name in MIRROR_CONTROL:
            rows[name], missed = PC.mirror_misses(reads[name], name, PC.load_mirror_form(store, name), report["forms"][name]["bleu"])
            misses += missed
    result = dict(instrument=args.instrument, stored=rows, misses=misses, reproduced=not misses, code_digest=digest, environment=place)
    if not (out / "control.json").exists():
        P.write_report_once(out / "control.json", result)
    print(json.dumps(result), flush=True)
    if result["reproduced"]:
        return 0
    key = f"{args.void_prefix.rstrip('/')}/{args.instrument}-{digest}.json"
    if not store.exists(key):
        store.put(key, json.dumps(dict(kind=f"{PROBE}-void", instrument=args.instrument, code_digest=digest, environment=place, control=result), indent=1, sort_keys=True).encode())
    print(f"ALERT {args.instrument}'s anchors do not reproduce their stored reads: {misses}. Its read is void: no SignAvatars form follows on it, no retry", flush=True)
    return 3


# ---- the measures and the categories (the declared rule's arithmetic) --------------------------------------------------------

def quantiles(values, level: float = .95) -> list | None:
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    tail = (1 - level) / 2 * 100
    return [round(float(np.percentile(v, tail)), 4), round(float(np.percentile(v, 100 - tail)), 4)]


def metric_draws(reads: dict, idx: np.ndarray) -> dict:
    """{metric: {form: (point, draws)}} under one joint bootstrap ``idx`` over clips. Likelihood is each clip's NLL under blank minus under the form (nats, own reference), averaged."""
    refs = reads["real_two_view"]["references"]
    blank = np.asarray(reads["blank"]["nll"])[:, 0]
    out = dict(bleu={}, likelihood_minus_blank={})
    for name, read in reads.items():
        stats = M.bleu_statistics(read["hypotheses"], refs)
        out["bleu"][name] = (float(M.bleu_from_statistics(stats.sum(0))), M.bleu_from_statistics(stats[idx].sum(1)))
        d = M.delta_nll(blank, np.asarray(read["nll"])[:, 0])
        out["likelihood_minus_blank"][name] = (float(d.mean()), d[idx].mean(1))
    return out


def position(draws: dict, form: str, low: str, high: str) -> dict:
    """The form between ``low`` (0) and ``high`` (1): point, 95% and 98.3% paired intervals, and the gap high − low with its interval."""
    (f, fd), (lo, lod), (hi, hid) = draws[form], draws[low], draws[high]
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (fd - lod) / (hid - lod)
    gap = hid - lod
    return dict(point=round((f - lo) / (hi - lo), 4) if hi != lo else None, ci95=quantiles(share), ci983=quantiles(share, 1 - .05 / 3),
                gap=dict(point=round(hi - lo, 5), ci95=quantiles(gap)), form_minus_low=dict(point=round(f - lo, 5), ci95=quantiles(fd - lod)),
                high_minus_form=dict(point=round(hi - f, 5), ci95=quantiles(hid - fd)))


def category(row: dict, ci: str = "ci95") -> str:
    """The declared categories for one position: no resolved gap, or no interval, is unresolved; lower bound at or above 2/3 is two-view-like; upper bound at or below 1/3 is monocular-like; an interval inside (0, 1) is between; anything else is unresolved."""
    gap, interval = row["gap"]["ci95"], row[ci]
    if gap is None or interval is None or row["point"] is None or not gap[0] > 0:
        return "unresolved"
    lower, upper = interval
    if lower >= TWO_VIEW_LIKE:
        return "two-view-like"
    if upper <= MONOCULAR_LIKE:
        return "monocular-like"
    if lower > 0 and upper < 1:
        return "between"
    return "unresolved"


def flags(row: dict) -> list[str]:
    interval = row["ci95"]
    out = []
    if interval and interval[0] > 1:
        out.append("above two-view: investigate before believing it")
    if interval and interval[1] < 0:
        out.append("below monocular: investigate before believing it")
    return out


def instrument_verdict(positions: dict) -> dict:
    """One instrument's category: the marks-free pair's, when BLEU and likelihood agree; unresolved when they do not. The marked pair and the controls are reported beside it."""
    cats = {m: category(positions["marks_free"][m]) for m in METRICS}
    agreed = cats["bleu"] if cats["bleu"] == cats["likelihood_minus_blank"] else "unresolved"
    marked = {m: category(positions["marked"][m]) for m in METRICS}
    controls = {}
    for kind in ("thumb", "calm_fingers", "wrist"):
        if kind in positions:
            controls[kind] = {m: category(positions[kind][m]) for m in METRICS}
    calm = controls.get("calm_fingers")
    qualified = bool(calm) and any(calm[m] != marked[m] for m in METRICS)
    bonferroni = {m: category(positions["marks_free"][m], "ci983") for m in METRICS}
    return dict(category=agreed, by_metric=cats, metrics_agree=cats["bleu"] == cats["likelihood_minus_blank"], marked=marked, controls=controls,
                smoothness_sensitive=qualified, at_98_3=dict(by_metric=bonferroni, changes=any(bonferroni[m] != cats[m] for m in METRICS)),
                flags={m: flags(positions["marks_free"][m]) for m in METRICS})


LEADS = {
    "two-view-like": "Better hands recover v1's two-view reading: the hands are a large part of v1's path gap. W7 (re-extraction) becomes a candidate, gated on W4 also finding monocular handshapes wrong; without W4's agreement, no W7.",
    "monocular-like": "Better hands do not recover v1's reading: v1's path gap lies elsewhere (body, wrist, timing or v1's fit to two-view). No W7 for v1's sake; the work goes to generation.",
    "between": "Better hands recover part of v1's reading. No W7 on this alone: W4 decides whether monocular handshapes are wrong.",
    "unresolved": "This read cannot place SignAvatars hands on v1: W6 (one instrument trained on both paths), then decide.",
}


def leads(verdicts: dict) -> dict:
    """What v1's category leads to, per the declared rule; the parent and the mirror stand beside it and move nothing alone."""
    v1 = verdicts.get("v1")
    if v1 is None:
        return dict(decision=None, reason="v1 was not read or its read is void: nothing follows; the rule's route for a void read is a rerun with new code and a recorded cause")
    route = LEADS[v1["category"]]
    if v1["category"] == "two-view-like" and v1["smoothness_sensitive"]:
        route += " The calm-finger control falls in another category: part of this may be smoothness, so it counts toward W7 only if W4 is clear."
    beside = {k: verdicts[k]["category"] for k in ("parent", "mirror") if k in verdicts}
    notes = []
    if beside.get("parent") and beside["parent"] != v1["category"]:
        notes.append("The parent reads otherwise than v1: v1's fit to two-view keypoints is part of what v1 reads.")
    if beside.get("mirror") == "monocular-like":
        notes.append("The mirror, trained on the monocular path, places SignAvatars hands with monocular: expected of its fit, not evidence on content.")
    return dict(decision=v1["category"], route=route, beside=beside, notes=notes)


def restrict(read: dict, signs: list[str]) -> dict:
    where = {s: i for i, s in enumerate(read["signs"])}
    pick = [where[s] for s in signs]
    out = dict(read)
    for key in ("signs", "groups", "references", "hypotheses", "nll", "seconds_over_reference", "valid_frame_share"):
        out[key] = [read[key][i] for i in pick]
    out["part_validity"] = {k: [v[i] for i in pick] for k, v in read["part_validity"].items()}
    return out


def positions_of(reads: dict, idx: np.ndarray) -> tuple[dict, dict]:
    draws = metric_draws(reads, idx)
    out = {}
    for pair, (form, low, high) in PAIRS.items():
        out[pair] = {m: position(draws[m], form, low, high) for m in METRICS}
    for kind, form in CONTROLS.items():
        if form in reads:
            out[kind] = {m: position(draws[m], form, "real_monocular", "real_two_view") for m in METRICS}
            out[kind]["minus_main"] = {m: dict(point=round(draws[m][form][0] - draws[m]["real_signavatars"][0], 5), ci95=quantiles(draws[m][form][1] - draws[m]["real_signavatars"][1])) for m in METRICS}
    points = {m: {f: round(v[0], 5) for f, v in draws[m].items()} for m in METRICS}
    return out, points


def load_reads(out_dir: Path, instrument: str) -> dict:
    reads = {}
    for name in FORMS:
        path = out_dir / f"form-{name}.json"
        if path.exists():
            read = json.loads(path.read_bytes())
            if read.get("form") != name or read.get("instrument_name") != instrument:
                raise SystemExit(f"{path}: not {instrument}'s {name}")
            reads[name] = read
    missing = [n for n in ANCHORS + SA_FORMS if n not in reads]
    if missing:
        raise SystemExit(f"{out_dir}: missing forms {missing}")
    P.check_same_run(reads, f"{instrument}'s forms")
    if len({(r["declared_read"], json.dumps(r["list"], sort_keys=True)) for r in reads.values()}) != 1:
        raise SystemExit(f"{out_dir}: forms of different lists, or a smoke mixed with a declared read")
    return reads


def run_merge(args) -> int:
    P.check_pins()
    PC.check_instrument(args.instrument)
    L.refuse_existing(None, None, args.output_file)
    out_dir = Path(args.out_dir)
    all_reads = load_reads(out_dir, args.instrument)
    first = all_reads["real_two_view"]
    declared = first["declared_read"]
    control = passed_control(out_dir, args.instrument) if declared else None
    common = set.intersection(*(set(r["signs"]) for r in all_reads.values()))
    shared = [s for s in first["signs"] if s in common]
    if not shared:
        raise SystemExit("the forms share no clip")
    reads = {n: restrict(r, shared) for n, r in all_reads.items()}
    idx = np.random.default_rng(0).integers(0, len(shared), (BOOT, len(shared)))
    positions, points = positions_of(reads, idx)
    verdict = instrument_verdict(positions)
    groups = dict(zip(first["signs"], first["groups"]))
    per_signer = {}
    for signer in sorted(set(groups[s] for s in shared)):
        here = [s for s in shared if groups[s] == signer]
        sub = {n: restrict(r, here) for n, r in reads.items()}
        sidx = np.random.default_rng(0).integers(0, len(here), (BOOT, len(here)))
        per_signer[signer] = dict(clips=len(here), positions=positions_of(sub, sidx)[0]["marks_free"])
    alerts = []
    if declared and len(shared) < SHARED_FLOOR:
        alerts.append(f"{len(shared)} shared clips, under {SHARED_FLOOR}")
    if declared and M.bleu_ci_fast(reads["blank"]["hypotheses"], reads["blank"]["references"])[0] >= M.bleu_ci_fast(reads["real_two_view"]["hypotheses"], reads["real_two_view"]["references"])[0]:      # a smoke's few clips are noise
        alerts.append("blank reads at or above real two-view")
    report = dict(kind=f"{PROBE}-report", report_only=True, note=NOT_DECIDED, instrument_name=args.instrument, instrument=first["instrument"], declared_read=declared,
                  smoke=None if declared else "SMOKE on c02 train clips: plumbing, not a read", list=first["list"], code_digest=first["code_digest"], environment=first["environment"],
                  clips=dict(list=len(first["signs"]), shared=len(shared)), points=points, positions=positions, verdict=None if (alerts or not declared) else verdict, verdict_if_declared=verdict,
                  per_signer=per_signer, validity={n: {part: round(float(np.mean(v)), 5) for part, v in r["part_validity"].items()} for n, r in reads.items()},
                  hands={n: r.get("hands") for n, r in all_reads.items()}, control=control, alerts=alerts,
                  resources={n: {k: r.get(k) for k in ("read_seconds", "build_seconds", "peak_rss_bytes", "gpu_peak_reserved_bytes")} for n, r in all_reads.items()})
    L.write_once(None, None, args.output_file, report)
    print(json.dumps(dict(merged=args.output_file, instrument=args.instrument, shared=len(shared), points=points, verdict=verdict["category"], by_metric=verdict["by_metric"], alerts=alerts)), flush=True)
    return 0


def run_verdict(args) -> int:
    """The three instruments' categories side by side and what v1's leads to, per the declared rule."""
    L.refuse_existing(None, None, args.output_file)
    reports = [json.loads(Path(p).read_text()) for p in args.reports]
    names = [r["instrument_name"] for r in reports]
    if len(set(names)) != len(names) or any(n not in INSTRUMENT_NAMES for n in names):
        raise SystemExit(f"reports of {names}: one per instrument")
    if len({r["code_digest"] for r in reports}) != 1 or len({r["declared_read"] for r in reports}) != 1:
        raise SystemExit("the reports are of different code or mix a smoke with a declared read")
    declared = reports[0]["declared_read"]
    verdicts = {r["instrument_name"]: r["verdict"] for r in reports if r.get("verdict")}
    summary = dict(kind=f"{PROBE}-verdict", report_only=True, declared_read=declared, code_digest=reports[0]["code_digest"], instruments={r["instrument_name"]: dict(category=(r["verdict"] or {}).get("category"), alerts=r["alerts"], points=r["points"]) for r in reports},
                   leads=leads(verdicts) if declared else dict(decision=None, reason="a smoke: plumbing only"))
    L.write_once(None, None, args.output_file, summary)
    print(json.dumps(summary["leads"]), flush=True)
    return 0


def run_check(args) -> int:
    """Exit 3 on broken plumbing (alerts, a declared report without its control, no verdict on a declared read). It judges no form."""
    report = json.loads(Path(args.report).read_text())
    problems = list(report["alerts"])
    if report.get("report_only") is not True:
        problems.append("the report does not say report_only")
    if report.get("declared_read") and not (report.get("control") or {}).get("reproduced"):
        problems.append("a declared read without its passed control")
    if report.get("declared_read") and report.get("verdict") is None:
        problems.append("a declared read without a verdict")
    for line in problems:
        print(f"ALERT {line}", flush=True)
    print(json.dumps(dict(problems=problems)), flush=True)
    return 3 if problems else 0


def run_preflight(args) -> int:
    from train_text_to_motion import make_store
    P.check_pins()
    rule = check_declared(args.declared_sha)
    store = make_store(args.store)
    if store.exists(args.final_key):
        raise SystemExit(f"{args.final_key} exists: this read is finished (write-once)")
    for name in INSTRUMENT_NAMES:
        key = f"{args.void_prefix.rstrip('/')}/{name}-{code_digest()}.json"
        if store.exists(key):
            raise SystemExit(f"{key}: this code's read of {name} is void; a rerun needs new code")
    sa_pins()
    print(json.dumps(dict(preflight="clear", code_digest=code_digest(), rule_sha256=rule)), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type the mirror's stored forms were read on, the SignAvatars pins, and the digest."""
    P.check_pins()
    PC.check_gpu(args.expect_gpu)
    sa_pins()
    print(json.dumps(dict(inputs="clear", gpu=P.environment().get("gpu"), code_digest=code_digest())), flush=True)
    return 0


def run_upload_log(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if store.exists(args.key):
        raise SystemExit(f"{args.key} exists (write-once)")
    store.put(args.key, Path(args.file).read_bytes())
    print(json.dumps(dict(log=args.key)), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight")
    pre.add_argument("--store", default="r2")
    pre.add_argument("--final-key", required=True)
    pre.add_argument("--void-prefix", required=True)
    pre.add_argument("--declared-sha", required=True)
    inputs = sub.add_parser("inputs", help="the GPU type and the pins, before any spend")
    inputs.add_argument("--expect-gpu", help="underscores for spaces; another type stops the job")
    conv = sub.add_parser("convert", help="SignAvatars states onto local disk; never uploaded")
    conv.add_argument("--store", default="r2")
    conv.add_argument("--sa-dir", required=True)
    conv.add_argument("--smoke-train", type=int, default=0)
    conv.add_argument("--wrist", action="store_true")
    read = sub.add_parser("read")
    read.add_argument("--store", default="r2")
    read.add_argument("--instrument", required=True, choices=INSTRUMENT_NAMES)
    read.add_argument("--forms", required=True, help="anchors, signavatars, or a comma list")
    read.add_argument("--sa-dir")
    read.add_argument("--out-dir", required=True)
    read.add_argument("--resume", action="store_true")
    read.add_argument("--wrist", action="store_true")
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
    verdict.add_argument("--reports", nargs="+", required=True)
    verdict.add_argument("--output-file", required=True)
    check = sub.add_parser("check")
    check.add_argument("--report", required=True)
    upload = sub.add_parser("upload")
    upload.add_argument("--store", default="r2")
    upload.add_argument("--out-dir", required=True)
    upload.add_argument("--prefix", required=True)
    upload.add_argument("--partial", action="store_true")
    log = sub.add_parser("upload-log")
    log.add_argument("--store", default="r2")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return dict(preflight=run_preflight, inputs=run_inputs, convert=run_convert, read=run_read, control=run_control, merge=run_merge, verdict=run_verdict, check=run_check, upload=P.run_upload, **{"upload-log": run_upload_log})[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
