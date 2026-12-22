"""Continuous-signing word bank (docs/research/two_week_build_plan.md, Track 2): segment captioned continuous signing
into word spans with the pipeline selector (recogniser v3d), validate the spans on ASLLRP's gloss-timed sentences,
and write the bank. The segmentation itself is ``signtranslator.generation.word_bank`` (pure, tested); its validation
metrics and the utilities on the bank are ``word_bank_tools``.

Subcommands:
- ``code-digest``: SHA-256 over the whole code tree the job imports (``code_files``: ``signtranslator/``, ``scripts/``,
  ``runpod/fleet/``, ``configs/``, ``pyproject.toml``): the frozen-bundle pin. The pod job refuses to
  run when its bundle's digest is not ``EXPECT_CODE_SHA``.
- ``inputs``: the pins hold (selector checkpoint and config, the r10 mix, the monocular reports, the GPU type, the code
  digest). Prints counts only.
- ``plan``: the work list. How2Sign train, signers c02 and c04 only (``word_bank.check_signer`` raises on any other
  signer of a train record; val and test records are never selected), on both paths: two-camera (the r10 mix's
  ``how2sign-two-view-text-v1`` states) and one-camera (``derived/how2sign-video-estimate-v1``, the pinned train report
  shards, the same clip by exact sign); and a fixed YouTube-ASL train subset (``--youtube`` clips, at most
  ``--per-channel`` per channel; a channel stands in for a signer). Two-camera states are never spotted: each How2Sign
  one-camera item carries its two-camera clip, and the run carries the one-camera spans onto it (``carry_two_view``:
  the two clocks must be a slice of one another, the rates 24 fps and the lengths their clocks'). Each item carries its caption's candidates
  (``word_bank.caption_candidates`` on the r10 training vocabulary, the composition's own selection) and a **null
  control**: the next item's candidate words (same corpus, not in its own caption), segmented beside it at the same
  gate. Emissions there estimate the bank's false-emission rate where no ground truth exists.
- ``run``: one shard (item k belongs to shard k mod S). Each clip is resampled to 24 fps, read by the selector on
  ``window_spans`` and segmented at the declared gate (``--gate-file`` with its SHA-256; a smoke may pass ``--gate``).
  Writes ``shard-SSS-of-NNN.jsonl`` (records) and ``.json`` (settings and counts only). A finished shard is skipped.
- ``merge``: every shard present, same settings, disjoint and complete; ``word_bank.check_bank`` on every record; the
  amendment (reports/word_bank_bank_rule.md, pinned): How2Sign and YouTube are each void, and excluded, when their
  own other-sentence control ratio on the bank's clips exceeds 1/4; both void gives ``complete: false, void: true``;
  ``bank.jsonl``, ``index.json`` (counts per corpus, path and word; null-control rates; duration summary) and, last,
  ``verdict.json``.
- ``upload`` / ``upload-log``: write-once to the store (``--partial`` for a failed job's work so far).
- ``asllrp-durations``: in-context core durations and inter-sign gaps from ASLLRP's gloss timings (train and val
  signers, Ben never read), per gloss and per selector label mapped to vocabulary entries
  (``word_bank_tools.gloss_timing_stats``). The bank's durations come from here, never from spotted spans.
- ``validate``: the ASLLRP harness (CPU is enough). ASLLRP train and val signers only (the test signer, Ben, is never
  read), each utterance's English translation as the caption. The gate is chosen and the bank voided by the declared
  rule (reports/word_bank_gate_rule.md, its SHA-256 pinned in ``word_bank_tools.DECLARED_RULE_SHA256``). Ground truth: the CSV's annotated sign spans whose Sign
  Bank gloss maps to exactly one selector label (the gloss map's ``exact`` method, as gate G7). Window reads are cached
  per utterance in ``--cache-dir``. The gate grid is swept on the dev half only (``word_bank_tools.split_half``), the
  gate is chosen by ``choose_gate``'s rule, and the report half is read once, at that gate, with the null control and
  the gloss-bag read (the clip's own gloss labels as candidates: the selector's spotting ceiling, apart from caption
  mismatch).

``stitched_forms`` (no subcommand; designed, not run): one sentence twice under the composition's own renderer
(``round15_stage2.render_form``): real isolated words (``oracle_material``) and real continuous bank instances
(``word_bank_tools.bank_material``), the same job, plan and timing; the diagnostic "continuous instances stitched vs
isolated words stitched".

The selector is the only model here. Instruments (v1, its parent, the mirror, recogniser v2) are refused by
``word_bank.check_selector_run``, and no module that loads one is imported (tests/test_word_bank.py checks both).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.generation import word_bank as wb  # noqa: E402
from signtranslator.generation import word_bank_tools as wt  # noqa: E402

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
PREFIX = f"{O}/round20/word-bank"
EVAL_MIX = f"{O}/round10-mixed-v1/manifest.json"
EVAL_MIX_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
MONOCULAR = "acquisition/2026-10-17-v1/derived/how2sign-video-estimate-v1"
MONOCULAR_STATES = f"{MONOCULAR}/states/"
# How2Sign's official train split only (scripts/path_read.py pins the same eight shards); never val or test reports.
MONOCULAR_REPORTS = {f"{MONOCULAR}/reports/train_rgb_front_clips-shard-{i:03d}-of-008.json": sha for i, sha in enumerate((
    "c4b5c02d8244ad61e61da231385318f07a73f738452f806d2ce3c2150d02fda7", "8caf0176fcf6318f4aa623658016676a89112bdc7d8c0c083a366e9885f135a8",
    "710e68880f745848a60efda1e2d3b217e9c64f64626ed03fbf62a75883b8a824", "2222b896371a3d1f0949671c241ba0d9d667dbda34ea80acd71bb13df14018de",
    "b4f8e34a4e98b4a4676df8ad693defe9a6e991fde20231f5308bcf28c20d784c", "6f2cd81d87be0386709ffe2ec73d566f932891a39bce01396a79e6c47baa697f",
    "a675fd716b2bc1fb3b398e25863c5851afaa25eca1f73025e256d4f3ee7cf407", "26361e9311dfce0ec5c6d2197c3f0c3e02a04e43da34c6f7e97d8a5fe8036804"))}
ASLLRP_MANIFEST = ("acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/gloss-manifest-v1/manifest.json",
                   "f8c40aead29ad1cf97c4a3986d326d475f07bf539deec87219ba69cd47e72944")
ASLLRP_CSV = "acquisition/2026-10-17-v1/asllrp-dai2-v1/asllrp-continuous/asllrp_sentence_signs_2025_06_28.csv"
ASLLRP_PAIRS = "acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/english-gloss-v1/pairs.json"
GLOSS_MAP = "acquisition/2026-10-17-v1/derived/signbank-v1/asl-citizen-gloss-map.json"
CODE_FILES = ("signtranslator/generation/word_bank.py", "signtranslator/generation/word_bank_tools.py",
              "scripts/word_bank.py", "runpod/fleet/word_bank.sh")
SEED = "word-bank-v1"
GATE_GRID = dict(min_score=(-3., -2., -1.5, -1., -.7, -.5, -.3, -.15),
                 min_margin=(-2., -1., -.5, 0., .5, 1., 2.),
                 min_loc_margin=(None, 0., .5, 1.),
                 length_penalty=(0., 1.))


# ---- store, code, pins ----------------------------------------------------------------------------------------------

def make_store(spec: str = "r2"):
    from signtranslator.data.text_motion_dataset import DirectoryStore, R2Store
    return R2Store(os.environ) if spec == "r2" else DirectoryStore(Path(spec[4:]))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


#: The code tree the job imports (the bundle is ``git archive`` of HEAD, so these are exactly the tracked files there).
CODE_TREE = ("signtranslator", "scripts", "runpod/fleet", "configs")
CODE_TOP = ("pyproject.toml",)
CODE_SUFFIXES = (".py", ".sh", ".json", ".md", ".toml")


def code_files(root: Path = ROOT) -> list[str]:
    """Every code file of ``CODE_TREE`` (and ``CODE_TOP``) under ``root``, relative, sorted; caches skipped."""
    out = [f for f in CODE_TOP if (root / f).is_file()]
    for d in CODE_TREE:
        for p in (root / d).rglob("*"):
            if p.is_file() and p.suffix in CODE_SUFFIXES and "__pycache__" not in p.parts and \
                    not any(part.startswith(".") for part in p.relative_to(root).parts):
                out.append(p.relative_to(root).as_posix())
    missing = [f for f in CODE_FILES if f not in out]
    if missing:
        raise SystemExit(f"the code tree lacks {missing}")
    return sorted(out)


def code_digest(root: Path = ROOT) -> str:
    """SHA-256 over every code file's path and bytes (``code_files``): the frozen-bundle pin."""
    h = hashlib.sha256()
    for f in code_files(root):
        h.update(f.encode() + b"\0" + (root / f).read_bytes() + b"\0")
    return h.hexdigest()


def pinned(store, key: str, sha: str) -> bytes:
    raw = store.get(key)
    if sha256(raw) != sha:
        raise SystemExit(f"{key}: SHA-256 {sha256(raw)[:12]} is not the pinned {sha[:12]}")
    return raw


def load_manifest(store, key: str, sha: str) -> dict:
    return json.loads(pinned(store, key, sha))


# ---- the selector ---------------------------------------------------------------------------------------------------

def selector_labels(store, run: str = wb.SELECTOR_RUN) -> list[str]:
    """The selector's label list from its run record (no checkpoint needed)."""
    wb.check_selector_run(run)
    run = json.loads(store.get(f"training-runs/{run}/run.json"))
    if run.get("config_sha256") != wb.SELECTOR_CONFIG_SHA256 or len(run["labels"]) != wb.SELECTOR_CLASSES:
        raise SystemExit("the selector's run record is not the pinned one")
    return list(run["labels"])


def load_selector(store, device: str = "cpu", *, run: str = wb.SELECTOR_RUN, cache: Path | None = None):
    """(model, labels): recogniser v3d's EMA weights from its pinned checkpoint. Any other run raises."""
    import torch
    from signtranslator.generation.sign_recognizer import SignRecognizer, SignRecognizerConfig
    wb.check_selector_run(run)                       # before any read of the run's record
    best = json.loads(store.get(f"training-runs/{run}/best.json"))
    wb.check_selector_run(run, best["checkpoint_key"])
    raw = None
    if cache is not None and (cache / "selector.pt").exists():
        raw = (cache / "selector.pt").read_bytes()
    if raw is None or sha256(raw) != wb.SELECTOR_CHECKPOINT_SHA256:
        raw = pinned(store, best["checkpoint_key"], wb.SELECTOR_CHECKPOINT_SHA256)
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "selector.pt").write_bytes(raw)
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if saved.get("config_sha256") != wb.SELECTOR_CONFIG_SHA256 or len(saved["labels"]) != wb.SELECTOR_CLASSES:
        raise SystemExit("the selector checkpoint's config or labels are not the pinned ones")
    model = SignRecognizer(SignRecognizerConfig.from_dict(saved["config"]))
    model.load_state_dict(saved.get("ema") or saved["model"])
    return model.to(device).eval(), list(saved["labels"])


def cut(state, start: int, stop: int):
    """Frames ``[start, stop)`` of ``state`` (``validate_sign_recognizer.cut``)."""
    from dataclasses import replace
    return replace(state, timestamps=state.timestamps[start:stop].copy(),
                   channels={n: replace(c, values=c.values[start:stop], valid=c.valid[start:stop],
                                        observed=c.observed[start:stop], confidence=c.confidence[start:stop])
                             for n, c in state.channels.items()})


def _to_device(motion, device):
    if str(device) == "cpu":
        return motion
    from dataclasses import replace
    channels = {name: replace(ch, values=ch.values.to(device), valid=ch.valid.to(device),
                              observed=ch.observed.to(device), confidence=ch.confidence.to(device))
                for name, ch in motion.channels.items()}
    return replace(motion, timestamps=motion.timestamps.to(device), frame_valid=motion.frame_valid.to(device),
                   lengths=motion.lengths.to(device), channels=channels)


def window_batch(full, spans: np.ndarray):
    """The windows' cuts ``[cut_lo, cut_hi)`` as one ``MotionBatch``, gathered from the clip's one-row batch ``full``
    (``collate_multichannel([state])``): every field exactly as ``collate_multichannel`` of the cut states would give
    it (frames past a window's length zero, invalid, unobserved), without building a state per window."""
    import torch
    from dataclasses import replace
    from signtranslator.data.multichannel import MotionBatch
    spans = np.asarray(spans)
    lo = torch.as_tensor(spans[:, 2], dtype=torch.int64)
    n = torch.as_tensor(spans[:, 3] - spans[:, 2], dtype=torch.int64)
    if len(n) == 0 or int(n.min()) < 1 or int(spans[:, 3].max()) > full.timestamps.shape[1]:
        raise ValueError("windows must be non-empty and inside the clip")
    L = int(n.max())
    ar = torch.arange(L)
    fv = ar[None, :] < n[:, None]                                         # (W, L)
    idx = (lo[:, None] + ar[None, :]).clamp(max=full.timestamps.shape[1] - 1)

    def take(x):
        g = x[0][idx]
        mask = fv.reshape(*fv.shape, *([1] * (g.dim() - 2)))
        return torch.where(mask, g, torch.zeros((), dtype=g.dtype))
    W = len(n)
    channels = {name: replace(ch, values=take(ch.values), valid=take(ch.valid), observed=take(ch.observed),
                              confidence=take(ch.confidence), provenance=ch.provenance * W)
                for name, ch in full.channels.items()}
    return MotionBatch(take(full.timestamps), fv, n, full.sample_ids * W, full.clock_ids * W, channels)


def window_logp(model, state, spans: np.ndarray, device: str = "cpu", batch: int = 512) -> np.ndarray:
    """(W, C) log-softmax of the selector over each window's cut ``[cut_lo, cut_hi)``."""
    import torch
    from signtranslator.data.multichannel import collate_multichannel
    if not len(spans):
        return np.zeros((0, wb.SELECTOR_CLASSES), np.float32)
    full = collate_multichannel([state])
    out = []
    with torch.no_grad():
        for i in range(0, len(spans), batch):
            motion = window_batch(full, spans[i:i + batch])
            out.append(torch.log_softmax(model(_to_device(motion, device)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def load_native(store, key: str, sha: str, fps: float = wb.FPS):
    """(state resampled to ``fps`` when its rate differs by more than 1%, the stored native timestamps): the state at
    ``key``, its hash checked."""
    from signtranslator.pose.multichannel import MultichannelMotion
    from signtranslator.pose.resample import resample_motion
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "s.npz"
        p.write_bytes(store.get(key))
        state = MultichannelMotion.load(p, expected_sha256=sha)
    ts = np.asarray(state.timestamps, dtype=np.float64).copy()
    native = 1. / float(np.median(np.diff(ts))) if len(ts) > 1 else fps
    if abs(native - fps) > .01 * fps:
        state = resample_motion(state, fps)
    return state, ts


def rate_of(ts) -> float:
    ts = np.asarray(ts, dtype=np.float64)
    return 1. / float(np.median(np.diff(ts))) if len(ts) > 1 else wb.FPS


def load_clip(store, key: str, sha: str, fps: float = wb.FPS):
    """(state, native rate, native frame count) (``load_native``)."""
    state, ts = load_native(store, key, sha, fps)
    return state, rate_of(ts), len(ts)


def carry_two_view(item, mono_state, mono_ts, two_state, two_ts, chosen, fps: float = wb.FPS) -> tuple[list, int]:
    """The one-camera spans (``chosen`` Candidates of ``mono_state``) carried onto the same clip's two-camera state:
    (records, spans dropped for lying outside it). Raises ``AlignmentRefused`` unless the two-camera clock is a slice
    of the one-camera clock, both native rates agree within 1%, and both resampled clips run at ``fps`` with the
    lengths their clocks imply, and the two-camera body channel names the one-camera state as its source
    (``source_sha256``, written by the triangulation)."""
    from dataclasses import replace
    wb.slice_start(mono_ts, two_ts)
    if abs(rate_of(mono_ts) - rate_of(two_ts)) > .01 * rate_of(mono_ts):
        raise wb.AlignmentRefused("the two paths' native rates differ")
    wb.check_rates(rate_of(mono_state.timestamps), rate_of(two_state.timestamps), fps=fps)
    for st, ts in ((mono_state, mono_ts), (two_state, two_ts)):
        expect = int(np.floor((ts[-1] - ts[0]) * fps + 1e-6)) + 1
        if abs(len(st.timestamps) - expect) > 1 or abs(float(st.timestamps[0]) - float(ts[0])) > 1e-6:
            raise wb.AlignmentRefused(f"a resampled clip has {len(st.timestamps)} frames, its clock implies {expect}")
    tv = item["two_view"]
    source = getattr(two_state.channels.get("body"), "source_sha256", None)
    if source != item["state_sha256"]:
        raise wb.AlignmentRefused(f"the two-camera body was not triangulated from this one-camera state ({source})")
    out, dropped = [], 0
    for c in chosen:
        span = wb.carry_span(c.lo, c.hi, fps=fps, mono_t0=float(mono_state.timestamps[0]),
                             two_t0=float(two_state.timestamps[0]), two_frames=len(two_state.timestamps))
        if span is None:
            dropped += 1
            continue
        rec = wb.bank_record(replace(c, lo=span[0], hi=span[1]), corpus=wb.H2S_TWO_VIEW, clip_id=item["clip_id"],
                             signer=item["signer"], caption=item["caption"], state_sha256=tv["state_sha256"], fps=fps)
        out.append(dict(rec, spotted_on=wb.H2S_MONOCULAR))
    return out, dropped


# ---- plan -----------------------------------------------------------------------------------------------------------

def vocabulary(manifest) -> dict:
    from signtranslator.generation.compositional import isolated_corpora, training_vocabulary
    return training_vocabulary(manifest, isolated_corpora(manifest))


def how2sign_records(manifest) -> list[dict]:
    """How2Sign two-camera train records with a state, c02 / c04 only. ``check_signer`` raises on any other signer of
    a train record; records of other partitions are never selected."""
    out = []
    for r in manifest["records"]:
        if r.get("corpus") != wb.H2S_TWO_VIEW or r.get("partition") != "train":
            continue
        wb.check_signer(wb.H2S_TWO_VIEW, r.get("signer_component"))
        if (r.get("continuous") or {}).get("state_key") and r.get("text"):
            out.append(r)
    return sorted(out, key=lambda r: r["sign"])


def monocular_rows(store, signs) -> dict:
    """{sign: (state_key, state_sha256)} from the pinned train report shards, for exactly ``signs``."""
    signs, rows = set(signs), {}
    for key, sha in sorted(MONOCULAR_REPORTS.items()):
        for row in json.loads(pinned(store, key, sha))["results"]:
            s = row.get("sample_id")
            if s not in signs or not row.get("state_key") or not row.get("state_sha256"):
                continue
            if row["state_key"] != f"{MONOCULAR_STATES}{s}.npz":
                raise SystemExit(f"{s}: its row names another clip's state")
            here = (row["state_key"], row["state_sha256"])
            if rows.setdefault(s, here) != here:
                raise SystemExit(f"{s}: two different monocular states")
    return rows


def youtube_records(manifest, n: int, per_channel: int) -> list[dict]:
    """A fixed draw of YouTube-ASL train clips with a caption and a state: channels shuffled by seed, at most
    ``per_channel`` clips each (also by seed), until ``n``."""
    pool = collections.defaultdict(list)
    for r in manifest["records"]:
        if r.get("corpus") == wb.YOUTUBE and r.get("partition") == "train" and r.get("text") and \
                (r.get("continuous") or {}).get("state_key"):
            ch = (r.get("source") or {}).get("channel_id")
            if ch:
                pool[ch].append(r)
    channels = sorted(pool)
    random.Random(f"{SEED}|channels").shuffle(channels)
    out = []
    for ch in channels:
        rs = sorted(pool[ch], key=lambda r: r["sign"])
        out += random.Random(f"{SEED}|{ch}").sample(rs, min(per_channel, len(rs)))
        if len(out) >= n:
            break
    return sorted(out[:n], key=lambda r: r["sign"])


#: Corpora the selector reads. How2Sign two-camera states are never read by it (v3d was trained on one-camera states):
#: their spans are the one-camera clip's, carried over (``carry_two_view``).
SPOTTED = (wb.H2S_MONOCULAR, wb.YOUTUBE)


def build_items(groups: dict, vocab, labels, *, excluded_texts=frozenset()) -> tuple[list[dict], dict]:
    """Work items of every group (corpus -> [(record, state_key, state_sha256, signer[, extra fields])]) with
    candidates and the null control (the next item's candidates in the group that are not its own), interleaved
    across groups. Only ``SPOTTED`` corpora. A caption whose normalised text (``round20_lib.text_key``) is in
    ``excluded_texts`` (the How2Sign validation pool's: D20, C20 and the rater draw) is dropped and counted."""
    from signtranslator.generation.compositional import normalise
    lab = set(labels)
    out, counts = {}, collections.Counter()
    for corpus, rows in groups.items():
        items = []
        for row in rows:
            r, key, sha, signer = row[:4]
            extra = row[4] if len(row) > 4 else {}
            if corpus not in SPOTTED:
                raise SystemExit(f"{corpus} is never spotted (two-camera spans come from the one-camera clip)")
            wb.check_signer(corpus, signer)
            counts[f"{corpus}:clips"] += 1
            if " ".join(normalise(r["text"])) in excluded_texts:
                counts[f"{corpus}:dropped_evaluation_text"] += 1
                continue
            c = wb.caption_candidates(r["text"], vocab, lab)
            counts[f"{corpus}:unlabelled_entries"] += len(c["unlabelled"])
            if not c["candidates"]:
                counts[f"{corpus}:no_candidate"] += 1
                continue
            counts[f"{corpus}:seconds"] += float((r.get("continuous") or {}).get("seconds") or 0.)
            items.append(dict(corpus=corpus, path=wb.PATHS[corpus], clip_id=r["sign"], signer=signer, state_key=key,
                              state_sha256=sha, caption=r["text"], candidates=[list(x) for x in c["candidates"]],
                              **extra))
        caps = [[tuple(x) for x in it["candidates"]] for it in items]
        for k, it in enumerate(items):
            it["null_candidates"] = [list(x) for x in wb.control_candidates(caps, k)]
        out[corpus] = items
        counts[f"{corpus}:items"] = len(items)
        counts[f"{corpus}:candidates"] = sum(len(i["candidates"]) for i in items)
    merged = [x for group in zip_longest_all(list(out.values())) for x in group]
    for i, it in enumerate(merged):
        it["index"] = i
    return merged, dict(counts)


def zip_longest_all(lists):
    n = max((len(x) for x in lists), default=0)
    for i in range(n):
        yield [x[i] for x in lists if i < len(x)]


def plan_main(args) -> int:
    store = make_store(args.store)
    labels = selector_labels(store)
    manifest = load_manifest(store, EVAL_MIX, EVAL_MIX_SHA)
    vocab = vocabulary(manifest)
    h2s = how2sign_records(manifest)
    if args.smoke:
        h2s = h2s[:args.smoke]
    mono = monocular_rows(store, [r["sign"] for r in h2s])
    groups = {wb.H2S_MONOCULAR: [(r, *mono[r["sign"]], r["signer_component"],
                                  dict(two_view=dict(state_key=r["continuous"]["state_key"],
                                                     state_sha256=r["continuous"]["state_sha256"])))
                                 for r in h2s if r["sign"] in mono]}
    yt = youtube_records(manifest, args.smoke or args.youtube, args.per_channel) if (args.youtube or args.smoke) else []
    groups[wb.YOUTUBE] = [(r, r["continuous"]["state_key"], r["continuous"]["state_sha256"],
                           f"yt:{r['source']['channel_id']}") for r in yt]
    from round20_lib import text_key, validation_pool
    excluded_texts = {text_key(r["text"]) for r in validation_pool(manifest)}
    del manifest
    items, counts = build_items(groups, vocab, labels, excluded_texts=excluded_texts)
    counts["evaluation_texts"] = len(excluded_texts)
    counts["how2sign_without_monocular"] = len(h2s) - len(groups[wb.H2S_MONOCULAR])     # no span on either path
    counts["how2sign_two_view_carried"] = sum(1 for it in items if it.get("two_view"))
    plan = dict(kind="word-bank-plan", bank_version=wb.BANK_VERSION, mix=dict(key=EVAL_MIX, sha256=EVAL_MIX_SHA),
                monocular_reports=MONOCULAR_REPORTS, youtube=args.youtube, per_channel=args.per_channel,
                smoke=args.smoke, selector=wb.SELECTOR_RUN, vocabulary_entries=len(vocab), counts=counts, items=items)
    payload = json.dumps(plan, sort_keys=True).encode()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(payload)
    print(json.dumps(dict(plan_sha256=sha256(payload), items=len(items), counts=counts)), flush=True)
    return 0


# ---- run ------------------------------------------------------------------------------------------------------------

def gate_of(args) -> tuple[wb.Gate, dict]:
    if args.gate_file:
        raw = Path(args.gate_file).read_bytes()
        if sha256(raw) != args.gate_sha256:
            raise SystemExit("--gate-file: SHA-256 is not --gate-sha256")
        report = json.loads(raw)
        if report.get("rule_sha256") != wt.DECLARED_RULE_SHA256:
            raise SystemExit("--gate-file: not chosen under the declared rule (reports/word_bank_gate_rule.md)")
        if report.get("chosen") is None or report.get("report") is None:
            raise SystemExit("--gate-file: the validation chose no gate (its rule was not met)")
        if (report.get("verdict") or {}).get("void") is not False:
            raise SystemExit("--gate-file: the bank is VOID by the report half (or no verdict)")
        return wb.Gate.from_dict(report["chosen"]["gate"]), dict(source="gate-file", sha256=args.gate_sha256)
    if not args.gate:
        raise SystemExit("a gate is required: --gate-file with --gate-sha256, or --gate=SCORE,MARGIN[,LOC[,LP]] (smoke)")
    parts = [float(x) for x in args.gate.split(",")]
    if not 2 <= len(parts) <= 4:
        raise SystemExit("--gate SCORE,MARGIN[,LOC[,LENGTH_PENALTY]]")
    return wb.Gate(*parts), dict(source="explicit", smoke_only=True)


def clip_records(item, compact, spans, label_index, gate, fps) -> tuple[list[dict], dict]:
    res = wb.segment(compact, spans, [tuple(x) for x in item["candidates"]], label_index, gate)
    recs = [wb.bank_record(c, corpus=item["corpus"], clip_id=item["clip_id"], signer=item["signer"],
                           caption=item["caption"], state_sha256=item["state_sha256"], fps=fps) for c in res["spans"]]
    null = wb.segment(compact, spans, [tuple(x) for x in item["null_candidates"]], label_index, gate) \
        if item["null_candidates"] else dict(spans=[], method="exact")
    return recs, dict(chosen=res["spans"], method=res["method"], null_method=null["method"], gated=res["words_gated"],
                      null_emitted=len(null["spans"]), null_candidates=len(item["null_candidates"]))


def shard_name(shard: int, shards: int) -> str:
    return f"shard-{shard:03d}-of-{shards:03d}"


def run_main(args) -> int:
    from concurrent.futures import ThreadPoolExecutor
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = shard_name(args.shard, args.shards)
    if (out / f"{name}.json").exists():
        print(json.dumps(dict(shard=name, skipped="finished")), flush=True)
        return 0
    plan_raw = Path(args.plan).read_bytes()
    plan = json.loads(plan_raw)
    gate, gate_info = gate_of(args)
    grid = wb.WindowGrid()
    store = make_store(args.store)
    device = args.device
    model, labels = load_selector(store, device, cache=Path(args.cache_dir) if args.cache_dir else None)
    label_index = {g: i for i, g in enumerate(labels)}
    items = [it for it in plan["items"] if it["index"] % args.shards == args.shard]
    counts, failed, records = collections.Counter(), [], []
    started = time.time()

    def load(it):
        try:
            mono = load_native(store, it["state_key"], it["state_sha256"])
            two = load_native(store, it["two_view"]["state_key"], it["two_view"]["state_sha256"]) \
                if it.get("two_view") else None
            return it, (mono, two), None
        except Exception as e:                       # noqa: BLE001  a bad clip is counted, never silently dropped
            return it, None, type(e).__name__

    with ThreadPoolExecutor(args.workers) as pool:
        for k, (it, loaded, error) in enumerate(pool.map(load, items)):
            key = it["corpus"]
            if loaded is None:
                failed.append(dict(clip_id=it["clip_id"], corpus=key, error=error))
                counts[f"{key}:failed"] += 1
                continue
            (state, native_ts), two = loaded
            spans = wb.window_spans(len(state.timestamps), grid)
            ids = [label_index[lb] for _, lb in it["candidates"] + it["null_candidates"]]
            compact = wb.compact_reads(window_logp(model, state, spans, device, args.batch), ids)
            recs, info = clip_records(it, compact, spans, label_index, gate, grid.fps)
            records += recs
            if two is not None:
                try:
                    carried, dropped = carry_two_view(it, state, native_ts, two[0], two[1], info["chosen"], grid.fps)
                except wb.AlignmentRefused as e:
                    failed.append(dict(clip_id=it["clip_id"], corpus=wb.H2S_TWO_VIEW, error=f"AlignmentRefused: {e}"))
                    counts[f"{wb.H2S_TWO_VIEW}:failed"] += 1
                else:
                    records += carried
                    counts[f"{wb.H2S_TWO_VIEW}:clips"] += 1
                    counts[f"{wb.H2S_TWO_VIEW}:candidates"] += len(it["candidates"])
                    counts[f"{wb.H2S_TWO_VIEW}:records"] += len(carried)
                    counts[f"{wb.H2S_TWO_VIEW}:dropped_outside"] += dropped
            counts[f"{key}:clips"] += 1
            counts[f"{key}:candidates"] += len(it["candidates"])
            counts[f"{key}:records"] += len(recs)
            counts[f"{key}:null_candidates"] += info["null_candidates"]
            counts[f"{key}:null_emitted"] += info["null_emitted"]
            counts[f"{key}:windows"] += len(spans)
            counts[f"{key}:frames"] += len(state.timestamps)
            counts["greedy"] += (info["method"] == "greedy") + (info["null_method"] == "greedy")
            if (k + 1) % args.log_every == 0:
                print(json.dumps(dict(shard=name, done=k + 1, of=len(items), records=len(records), failed=len(failed),
                                      seconds=round(time.time() - started, 1))), flush=True)
    wb.check_bank(records)
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode()
    summary = dict(shard=args.shard, shards=args.shards, items=len(items), counts=dict(counts), failed=failed,
                   records=len(records), records_sha256=sha256(body), seconds=round(time.time() - started, 1),
                   settings=settings_of(plan_raw, gate, gate_info, grid, device))
    (out / f"{name}.jsonl").write_bytes(body)
    (out / f"{name}.json").write_bytes(json.dumps(summary, indent=1, sort_keys=True).encode())   # last: marks done
    print(json.dumps(dict(shard=name, items=len(items), records=len(records), failed=len(failed),
                          seconds=summary["seconds"])), flush=True)
    return 0


def settings_of(plan_raw: bytes, gate, gate_info, grid, device) -> dict:
    return dict(bank_version=wb.BANK_VERSION, plan_sha256=sha256(plan_raw), gate=gate.to_dict(), gate_source=gate_info,
                grid=grid.to_dict(), keep=wb.KEEP, nms_iou=wb.NMS_IOU, exact_words=wb.EXACT_WORDS,
                selector=dict(run=wb.SELECTOR_RUN, checkpoint=wb.SELECTOR_CHECKPOINT,
                              sha256=wb.SELECTOR_CHECKPOINT_SHA256),
                code_sha256=code_digest(), device_kind="cuda" if str(device).startswith("cuda") else "cpu")


# ---- merge ----------------------------------------------------------------------------------------------------------

BANK_RULE_FILE = "reports/word_bank_bank_rule.md"


def merge_main(args) -> int:
    if sha256((ROOT / BANK_RULE_FILE).read_bytes()) != wt.BANK_RULE_SHA256:
        raise SystemExit(f"{BANK_RULE_FILE} is not the declared amendment")
    out, dest = Path(args.out_dir), Path(args.dest or args.out_dir)
    if (dest / "verdict.json").exists():
        raise SystemExit("verdict.json exists: the bank is merged once")
    plan = json.loads(Path(args.plan).read_bytes())
    summaries, records = [], []
    for s in range(args.shards):
        name = shard_name(s, args.shards)
        if not (out / f"{name}.json").exists():
            raise SystemExit(f"{name} is missing")
        summ = json.loads((out / f"{name}.json").read_bytes())
        body = (out / f"{name}.jsonl").read_bytes()
        if sha256(body) != summ["records_sha256"]:
            raise SystemExit(f"{name}: records differ from the shard's summary")
        summaries.append(summ)
        records += [json.loads(line) for line in body.decode().splitlines() if line]
    settings = {json.dumps(s["settings"], sort_keys=True) for s in summaries}
    if len(settings) != 1:
        raise SystemExit("the shards ran with different settings")
    if sum(s["items"] for s in summaries) != len(plan["items"]):
        raise SystemExit("the shards do not cover the plan")
    wb.check_bank(records)
    counts = collections.Counter()
    for s in summaries:
        counts.update(s["counts"])
    verdicts = wt.corpus_verdicts(counts)             # the amendment: per-corpus void on the bank's own control
    void_corpora = {c for v in verdicts.values() if v["void"] for c in v["excludes"]}
    excluded = collections.Counter(r["corpus"] for r in records if r["corpus"] in void_corpora)
    records = [r for r in records if r["corpus"] not in void_corpora]
    checked = wb.check_bank(records)
    all_void = all(v["void"] for v in verdicts.values())
    per = collections.Counter((r["corpus"], r["word"]) for r in records)
    by_corpus = {}
    for c in wb.BANK_CORPORA:
        clips, cands = counts.get(f"{c}:clips", 0), counts.get(f"{c}:candidates", 0)
        recs, ncand, nemit = counts.get(f"{c}:records", 0), counts.get(f"{c}:null_candidates", 0), counts.get(f"{c}:null_emitted", 0)
        by_corpus[c] = dict(path=wb.PATHS[c], clips=clips, failed=counts.get(f"{c}:failed", 0), candidates=cands,
                            records=recs, emitted_per_candidate=round(recs / cands, 4) if cands else None,
                            null_emitted_per_candidate=round(nemit / ncand, 4) if ncand else None,
                            words=sum(1 for (cc, _) in per if cc == c))
    words = collections.Counter(r["word"] for r in records)
    index = dict(settings=json.loads(next(iter(settings))), records=checked["records"], clips=checked["clips"],
                 by_corpus=by_corpus, words=len(words), words_with_5=sum(v >= 5 for v in words.values()),
                 greedy_assignments=counts.get("greedy", 0),
                 durations=wt.duration_stats(records)["overall"],
                 failed=sum(len(s["failed"]) for s in summaries), corpus_verdicts=verdicts,
                 excluded_void=dict(excluded), bank_rule_sha256=wt.BANK_RULE_SHA256,
                 dropped_evaluation_text={c: counts.get(f"{c}:dropped_evaluation_text", 0) for c in wb.BANK_CORPORA})
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "bank.jsonl").write_bytes(body)
    index["bank_sha256"] = sha256(body)
    (dest / "index.json").write_bytes(json.dumps(index, indent=1, sort_keys=True).encode())
    verdict = dict(complete=not all_void, void=all_void, records=index["records"], bank_sha256=index["bank_sha256"],
                   index_sha256=sha256((dest / "index.json").read_bytes()), failed=index["failed"],
                   void_groups=sorted(g for g, v in verdicts.items() if v["void"]), bank_rule_sha256=wt.BANK_RULE_SHA256)
    (dest / "verdict.json").write_bytes(json.dumps(verdict, indent=1, sort_keys=True).encode())
    print(json.dumps(dict(records=index["records"], clips=index["clips"], words=index["words"], failed=index["failed"],
                          void_groups=verdict["void_groups"], complete=verdict["complete"])), flush=True)
    return 0


# ---- upload ---------------------------------------------------------------------------------------------------------

def upload_main(args) -> int:
    """Every file under --out-dir to --prefix, write-once; ``verdict.json`` last (its presence means complete)."""
    store = make_store(args.store)
    files = sorted(p for p in Path(args.out_dir).rglob("*") if p.is_file())
    files.sort(key=lambda p: p.name == "verdict.json")
    for p in files:
        key = f"{args.prefix}/{p.relative_to(args.out_dir).as_posix()}"
        if store.exists(key):
            if args.partial:
                continue
            raise SystemExit(f"{key} exists: write-once")
        store.put(key, p.read_bytes())
    print(json.dumps(dict(uploaded=len(files), prefix=args.prefix)), flush=True)
    return 0


def fetch_main(args) -> int:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(pinned(make_store(args.store), args.key, args.sha256))
    return 0


def preflight_main(args) -> int:
    if make_store(args.store).exists(args.final_key):
        raise SystemExit(f"{args.final_key} exists: write-once")
    return 0


def upload_log_main(args) -> int:
    store = make_store(args.store)
    if store.exists(args.key):
        raise SystemExit(f"{args.key} exists")
    store.put(args.key, Path(args.file).read_bytes())
    return 0


def inputs_main(args) -> int:
    import torch
    if args.expect_code_sha and code_digest() != args.expect_code_sha:
        raise SystemExit(f"the code digest {code_digest()[:12]} is not the frozen bundle's {args.expect_code_sha[:12]}")
    if args.expect_gpu:
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        if name != args.expect_gpu.replace("_", " "):
            raise SystemExit(f"GPU {name!r} is not {args.expect_gpu!r}")
        if torch.cuda.device_count() != 1:
            raise SystemExit(f"{torch.cuda.device_count()} GPUs: the job uses exactly one")
    store = make_store(args.store)
    load_selector(store, "cpu", cache=Path(args.cache_dir) if args.cache_dir else None)
    pinned(store, EVAL_MIX, EVAL_MIX_SHA)
    for key, sha in MONOCULAR_REPORTS.items():
        pinned(store, key, sha)
    print(json.dumps(dict(inputs="ok", code_sha256=code_digest())), flush=True)
    return 0


# ---- validation on ASLLRP -------------------------------------------------------------------------------------------

def asllrp_utterances(store, labels) -> tuple[list[dict], dict]:
    """Train and val utterances (never the test signer) with an English translation, a state and annotated spans of
    selector labels: [{clip_id, signer, state_key, state_sha256, english, truth: [(label, a, b, u0, u1)]}]."""
    import csv
    from build_asllrp_gloss_manifest import PARTITION, signer as signer_of
    manifest = load_manifest(store, *ASLLRP_MANIFEST)
    pairs_raw, csv_raw, map_raw = store.get(ASLLRP_PAIRS), store.get(ASLLRP_CSV), store.get(GLOSS_MAP)
    english = {Path(p["utterance_video"]).stem: p["english"] for p in json.loads(pairs_raw)["pairs"]
               if p.get("utterance_video") and p.get("english") and p.get("partition") in ("train", "val")}
    index = set(labels)
    to_label = collections.defaultdict(set)
    for g, m in json.loads(map_raw)["mapping"].items():
        if m["method"] == "exact" and g in index:
            for c in m["candidates"]:
                to_label[c].add(g)
    spans = collections.defaultdict(list)
    for row in csv.DictReader(io.StringIO(csv_raw.decode("utf-8-sig"))):
        lab = to_label.get(row["Main entry gloss label"], ())
        if row["Hidden"] != "T" and len(lab) == 1:
            spans[Path(row["Utterance video filename"]).stem].append(
                (next(iter(lab)), int(row["Start frame of the sign video"]), int(row["End frame of the sign video"]),
                 int(row["Start frame of the containing utterance"]), int(row["End frame of the containing utterance"])))
    out, counts = [], collections.Counter()
    for r in manifest["records"]:
        if r.get("partition") not in ("train", "val"):
            continue
        who = signer_of(r["source"]["source"])
        wb.check_validation_signer(who)
        if PARTITION.get(who) not in ("train", "val"):
            raise SystemExit(f"{r['sign']}: signer {who} is not a train or val signer")
        stem = Path(r["source"]["utterance_video"]).stem
        counts["utterances"] += 1
        if stem not in english:
            counts["no_english"] += 1
            continue
        out.append(dict(clip_id=r["sign"], signer=who, state_key=r["continuous"]["state_key"],
                        state_sha256=r["continuous"]["state_sha256"], english=english[stem], truth=spans.get(stem, [])))
    inputs = dict(manifest=ASLLRP_MANIFEST[1], pairs=sha256(pairs_raw), csv=sha256(csv_raw), gloss_map=sha256(map_raw))
    return sorted(out, key=lambda u: u["clip_id"]), dict(counts=dict(counts), inputs=inputs)


def truth_seconds(truth, frames: int, native_fps: float):
    """[(label, start s, stop s)] of the annotated spans when the state is the whole utterance (frames = u1 - u0 + 1
    at the native rate); None when the CSV's utterance does not fit the state."""
    out = []
    for lab, a, b, u0, u1 in truth:
        if u1 - u0 + 1 != frames or not (u0 <= a <= b <= u1):
            return None
        out.append((lab, (a - u0) / native_fps, (b - u0 + 1) / native_fps))
    return out


def validation_reads(store, utterances, labels, vocab, cache: Path, model, device: str = "cpu", log_every: int = 50):
    """Per utterance: caption candidates, the null control's candidates (the next utterance's, not its own), the
    gloss-bag labels, truth in seconds and the compact window reads of all three (cached in ``cache``)."""
    grid = wb.WindowGrid()
    label_index = {g: i for i, g in enumerate(labels)}
    lab = set(labels)
    cache.mkdir(parents=True, exist_ok=True)
    tag = sha256(json.dumps(dict(grid=grid.to_dict(), selector=wb.SELECTOR_CHECKPOINT_SHA256)).encode())[:12]
    caps = [[tuple(x) for x in wb.caption_candidates(u["english"], vocab, lab)["candidates"]] for u in utterances]
    rows, counts = [], collections.Counter()
    started = time.time()
    for k, u in enumerate(utterances):
        cands = caps[k]
        unl = len(wb.caption_candidates(u["english"], vocab, lab)["unlabelled"])
        null = wb.control_candidates(caps, k)
        bag = sorted({t[0] for t in u["truth"]})
        keep = sorted({label_index[x] for _, x in cands + null} | {label_index[x] for x in bag} or {0})
        path = cache / f"{u['state_sha256'][:24]}-{tag}-{sha256(str(keep).encode())[:8]}.npz"
        if path.exists():
            z = np.load(path)
            compact = {k2: z[k2] for k2 in ("ids", "cols", "top1", "top1_id", "top2")}
            frames, native, native_frames = int(z["frames"]), float(z["native"]), int(z["native_frames"])
        else:
            state, native, native_frames = load_clip(store, u["state_key"], u["state_sha256"])
            frames = len(state.timestamps)
            compact = wb.compact_reads(window_logp(model, state, wb.window_spans(frames, grid), device), keep)
            np.savez(path, frames=frames, native=native, native_frames=native_frames, **compact)
        truth = truth_seconds(u["truth"], native_frames, native)
        if truth is None:
            counts["span_mismatch"] += 1
            continue
        counts["read"] += 1
        rows.append(dict(clip_id=u["clip_id"], signer=u["signer"], half=wt.split_half(u["clip_id"]), frames=frames,
                         candidates=cands, null=null, unlabelled=unl, bag=[(x, x) for x in bag], truth=truth,
                         compact=compact))
        if (k + 1) % log_every == 0:
            print(json.dumps(dict(done=k + 1, of=len(utterances), seconds=round(time.time() - started, 1))), flush=True)
    return rows, dict(counts)


def read_at(rows, gate, which: str = "candidates") -> list[list[dict]]:
    """``score_clip`` rows per clip at ``gate`` for its ``which`` candidates: ``candidates`` (the caption), ``null``
    (another utterance's caption words: what is found there is found by chance) or ``bag`` (its own gloss labels)."""
    grid = wb.WindowGrid()
    out = []
    for r in rows:
        cands = r[which]
        if "_spans" not in r:
            r["_spans"] = wb.window_spans(r["frames"], grid)
        reads = r.setdefault("_reads", {})
        missing = [x for x in cands if x[1] not in reads]
        if missing:
            reads.update(wb.word_reads(r["compact"], r["_spans"], missing, _LABEL_IDS))
        res = wb.segment(r["compact"], r["_spans"], cands, _LABEL_IDS, gate, reads=reads)
        emitted = [(c.label, c.lo / grid.fps, (c.hi + 1) / grid.fps) for c in res["spans"]]
        out.append(wt.score_clip(emitted, r["truth"], [lb for _, lb in cands]))
    return out


#: {label: id} of the selector's label list, set by ``validate_main`` before any read.
_LABEL_IDS: dict = {}


def gate_grid() -> list[wb.Gate]:
    import itertools
    import math
    return [wb.Gate(s, m, -math.inf if loc is None else loc, lam) for s, m, loc, lam in
            itertools.product(GATE_GRID["min_score"], GATE_GRID["min_margin"], GATE_GRID["min_loc_margin"],
                              GATE_GRID["length_penalty"])]


RULE_FILE = "reports/word_bank_gate_rule.md"


def half_read(rows, gate, *, boot: int) -> dict:
    """One half at one gate: the caption read (precision@IoU0.5, centre containment, recall), the other-sentence
    control and the rates of the declared rule."""
    own = wt.summarise(read_at(rows, gate), boot=boot)
    control = wt.summarise(read_at(rows, gate, which="null"), boot=boot)
    return dict(own, **wt.rates(own, control), control=control)


def validate_main(args) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    rule_raw = (ROOT / RULE_FILE).read_bytes()
    if sha256(rule_raw) != wt.DECLARED_RULE_SHA256:
        raise SystemExit(f"{RULE_FILE} is not the declared rule (SHA-256 {sha256(rule_raw)[:12]})")
    store = make_store(args.store)
    if args.output_key and store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists: write-once")
    cache = Path(args.cache_dir)
    model, labels = load_selector(store, "cpu", cache=cache)
    _LABEL_IDS.clear()
    _LABEL_IDS.update({g: i for i, g in enumerate(labels)})
    manifest = load_manifest(store, EVAL_MIX, EVAL_MIX_SHA)
    vocab = vocabulary(manifest)
    del manifest
    utterances, info = asllrp_utterances(store, labels)
    if args.limit:
        utterances = sorted(utterances, key=lambda u: sha256(f"{SEED}|{u['clip_id']}".encode()))[:args.limit]
        utterances.sort(key=lambda u: u["clip_id"])
    rows, counts = validation_reads(store, utterances, labels, vocab, cache, model, log_every=args.log_every)
    dev = [r for r in rows if r["half"] == "dev"]
    rep = [r for r in rows if r["half"] == "report"]
    table = []
    for g in gate_grid():
        h = half_read(dev, g, boot=0)
        table.append(dict(gate=g.to_dict(), key=g.key(), precision=h["precision"], recall=h["recall"],
                          emitted=h["emitted"], correct=h["correct"], present=h["present"],
                          emitted_absent=h["emitted_absent"], emitted_mislocated=h["emitted_mislocated"],
                          precision_centre=h["precision_centre"], own_rate=h["own_rate"],
                          control_rate=h["control_rate"], control_ratio=h["control_ratio"],
                          control_emitted=h["control"]["emitted"]))
    chosen = wt.choose_declared(table)
    report, verdict = None, None
    if chosen is not None and not args.dev_only:          # the report half: read once, at the chosen gate
        g = wb.Gate.from_dict(chosen["gate"])
        main = half_read(rep, g, boot=args.boot)
        main_rows = read_at(rep, g)
        report = dict(gate=chosen["gate"], **main, per_word=wt.per_word(main_rows, min_present=3),
                      gloss_bag=wt.summarise(read_at(rep, g, which="bag"), boot=args.boot),
                      by_signer={s: wt.summarise(read_at([r for r in rep if r["signer"] == s], g), boot=0)
                                 for s in sorted({r["signer"] for r in rep})})
        verdict = wt.void_verdict(report)
    cand = [len(r["candidates"]) for r in rows]
    result = dict(kind="word-bank-validation", bank_version=wb.BANK_VERSION, code_sha256=code_digest(),
                  selector=dict(run=wb.SELECTOR_RUN, sha256=wb.SELECTOR_CHECKPOINT_SHA256), grid=wb.WindowGrid().to_dict(),
                  rule_file=RULE_FILE, rule_sha256=wt.DECLARED_RULE_SHA256, rule=wt.DECLARED_RULE, dev_only=args.dev_only,
                  inputs=info["inputs"], utterance_counts=info["counts"], read_counts=counts, limit=args.limit,
                  halves=dict(dev=len(dev), report=len(rep)),
                  candidates=dict(total=int(sum(cand)), clips_without=int(sum(c == 0 for c in cand)),
                                  unlabelled_entries=int(sum(r["unlabelled"] for r in rows)),
                                  present=int(sum(lb in {t[0] for t in r["truth"]} for r in rows for _, lb in r["candidates"]))),
                  dev_table=table, chosen=chosen, report=report, verdict=verdict)
    payload = json.dumps(result, indent=1, sort_keys=True, default=float).encode()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(payload)
    if args.output_key:
        store.put(args.output_key, payload)
    keys = ("precision", "precision_centre", "recall", "own_rate", "control_rate", "control_ratio", "emitted")
    print(json.dumps(dict(sha256=sha256(payload), chosen=chosen, verdict=verdict,
                          report=None if report is None else {k: report[k] for k in keys})), flush=True)
    return 0


# ---- durations from ASLLRP gloss timings -------------------------------------------------------------------------------

def asllrp_timings(store, labels) -> tuple[list[dict], dict]:
    """Train and val utterances (Ben never read) with every visible annotated sign: ``{"clip_id", "signer", "fps",
    "signs": [(gloss, selector label or None, start, end)]}``; the annotation's rate is the utterance's frames over its
    stored seconds, (u1 - u0) / seconds."""
    import csv
    from build_asllrp_gloss_manifest import PARTITION, signer as signer_of
    manifest = load_manifest(store, *ASLLRP_MANIFEST)
    csv_raw, map_raw = store.get(ASLLRP_CSV), store.get(GLOSS_MAP)
    index = set(labels)
    to_label = collections.defaultdict(set)
    for g, m in json.loads(map_raw)["mapping"].items():
        if m["method"] == "exact" and g in index:
            for c in m["candidates"]:
                to_label[c].add(g)
    rows = collections.defaultdict(list)
    counts = collections.Counter()
    frame_fields = ("Start frame of the sign video", "End frame of the sign video",
                    "Start frame of the containing utterance", "End frame of the containing utterance")
    for row in csv.DictReader(io.StringIO(csv_raw.decode("utf-8-sig"))):
        if row["Hidden"] == "T":
            continue
        try:
            frames = [int(row[f]) for f in frame_fields]
        except (TypeError, ValueError):            # a gloss with stray quotes breaks the row's columns: counted
            counts["malformed_csv_rows"] += 1
            continue
        lab = to_label.get(row["Main entry gloss label"], ())
        rows[Path(row["Utterance video filename"]).stem].append(
            (row["Main entry gloss label"], next(iter(lab)) if len(lab) == 1 else None, *frames))
    out = []
    for r in manifest["records"]:
        if r.get("partition") not in ("train", "val"):
            continue
        who = signer_of(r["source"]["source"])
        wb.check_validation_signer(who)
        if PARTITION.get(who) not in ("train", "val"):
            raise SystemExit(f"{r['sign']}: signer {who} is not a train or val signer")
        signs = rows.get(Path(r["source"]["utterance_video"]).stem, [])
        counts["utterances"] += 1
        spans = {(u0, u1) for *_, u0, u1 in signs}
        seconds = float(r["continuous"].get("seconds") or 0.)
        if len(spans) != 1 or seconds <= 0 or any(not (u0 <= a <= b <= u1) for _, _, a, b, u0, u1 in signs):
            counts["skipped_no_or_inconsistent_annotation"] += 1
            continue
        u0, u1 = next(iter(spans))
        out.append(dict(clip_id=r["sign"], signer=who, fps=(u1 - u0) / seconds,
                        signs=[(g, lab, a - u0, b - u0) for g, lab, a, b, _, _ in signs]))
    return out, dict(counts=dict(counts), inputs=dict(manifest=ASLLRP_MANIFEST[1], csv=sha256(csv_raw),
                                                    gloss_map=sha256(map_raw)))


def durations_main(args) -> int:
    store = make_store(args.store)
    if args.output_key and store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists: write-once")
    labels = selector_labels(store)
    manifest = load_manifest(store, EVAL_MIX, EVAL_MIX_SHA)
    vocab = vocabulary(manifest)
    del manifest
    utterances, info = asllrp_timings(store, labels)
    stats = wt.gloss_timing_stats(utterances, label_entries=wt.label_entries(vocab, labels), isolated_seconds=vocab,
                                  min_n=args.min_n)
    fps = [u["fps"] for u in utterances]
    result = dict(kind="word-bank-asllrp-durations", source="ASLLRP gloss timings, train and val signers (Ben never "
                  "read); not spotted spans", code_sha256=code_digest(), **info, by_signer={
                      s: sum(u["signer"] == s for u in utterances) for s in sorted({u["signer"] for u in utterances})},
                  annotation_fps=dict(median=round(float(np.median(fps)), 3), min=round(min(fps), 3),
                                      max=round(max(fps), 3)), **stats)
    payload = json.dumps(result, indent=1, sort_keys=True).encode()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(payload)
    if args.output_key:
        store.put(args.output_key, payload)
    print(json.dumps(dict(sha256=sha256(payload), utterances=len(utterances), labels=len(stats["labels"]),
                          overall=stats["overall"])), flush=True)
    return 0


# ---- "real continuous words stitched" (designed, not run) -----------------------------------------------------------

def stitched_forms(job, clip: int, exemplars, load_bank, pools, *, loaded: dict, load_record, reference_seconds: float,
                   model: dict, timing: str = "sign-fitted", rule=None, fractions=None, margin: float = .1,
                   pick: int = 0) -> dict:
    """One sentence rendered twice by the composition's own path (``round15_stage2.render_form``), the same job, plan
    and timing: ``isolated`` (``oracle_material``: real isolated clips, the oracle's draws) and ``continuous``
    (``word_bank_tools.bank_material``: bank instances, exemplar ``pick``). Returns {form: (state, plan)} and the
    pieces' segments. Exemplars must come from ``exemplar_index`` (never an evaluation signer)."""
    import round15_stage2 as r2
    iso = r2.oracle_material(job, clip, pools, loaded=loaded, load=load_record, rule=rule, timing=timing,
                             fractions=fractions, margin=margin)
    cont = wt.bank_material(job, exemplars, load_bank, pick=pick)
    out = {}
    for name, material in (("isolated", iso), ("continuous", cont)):
        out[name] = r2.render_form(material, job, reference_seconds, model, timing=timing,
                                   sample_id=f"word-bank-{name}")
    return dict(forms=out, segments=dict(isolated=iso["segments"], continuous=cont["segments"]))


# ---- main -----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", default="r2")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("code-digest")
    i = sub.add_parser("inputs")
    i.add_argument("--expect-gpu")
    i.add_argument("--expect-code-sha")
    i.add_argument("--cache-dir")
    pl = sub.add_parser("plan")
    pl.add_argument("--out", required=True)
    pl.add_argument("--youtube", type=int, default=20000)
    pl.add_argument("--per-channel", type=int, default=60)
    pl.add_argument("--smoke", type=int, default=0, help="the first N How2Sign c02/c04 clips (both paths) and N YouTube")
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--shards", type=int, required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--gate-file")
    r.add_argument("--gate-sha256")
    r.add_argument("--gate", help="SCORE,MARGIN[,LOC[,LENGTH_PENALTY]]: smoke runs only (--gate=-1,0)")
    r.add_argument("--device", default="cpu")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--batch", type=int, default=512)
    r.add_argument("--cache-dir")
    r.add_argument("--log-every", type=int, default=200)
    m = sub.add_parser("merge")
    m.add_argument("--plan", required=True)
    m.add_argument("--out-dir", required=True, help="the shards' directory")
    m.add_argument("--dest", help="where bank.jsonl, index.json and verdict.json go (default: --out-dir)")
    m.add_argument("--shards", type=int, required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--key", required=True)
    f.add_argument("--sha256", required=True)
    f.add_argument("--out", required=True)
    pf = sub.add_parser("preflight")
    pf.add_argument("--final-key", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--out-dir", required=True)
    u.add_argument("--prefix", required=True)
    u.add_argument("--partial", action="store_true")
    ul = sub.add_parser("upload-log")
    ul.add_argument("--file", required=True)
    ul.add_argument("--key", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--cache-dir", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--output-key")
    v.add_argument("--limit", type=int, default=0)
    v.add_argument("--boot", type=int, default=1000)
    v.add_argument("--log-every", type=int, default=50)
    v.add_argument("--dev-only", action="store_true", help="sweep and choose on dev; never read the report half")
    du = sub.add_parser("asllrp-durations")
    du.add_argument("--out", required=True)
    du.add_argument("--output-key")
    du.add_argument("--min-n", type=int, default=3)
    args = p.parse_args(argv)
    if args.cmd == "code-digest":
        print(code_digest())
        return 0
    if args.cmd == "run" and args.gate and args.gate_file:
        p.error("--gate and --gate-file are exclusive")
    return dict(inputs=inputs_main, plan=plan_main, run=run_main, merge=merge_main, upload=upload_main,
                validate=validate_main, fetch=fetch_main, preflight=preflight_main, **{"asllrp-durations": durations_main},
                **{"upload-log": upload_log_main})[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
