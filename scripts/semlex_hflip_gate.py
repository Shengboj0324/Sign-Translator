"""The declared gate before re-extracting Sem-Lex from flipped frames at scale (report-only; CPU; nothing is written but
the local report).

docs/NEXT_PHASE_PLAN.md, "Round 14 diagnosis: the orientation claim is REFUTED" (2026-10-29, 00:42 UTC): Sem-Lex was
recorded by a mirrored webcam; MediaPipe on the stored pixels estimates a reflected signer and
``states-video-v1-unmirrored`` only reflects those estimates. ``extract_semlex_videos.py --hflip`` re-estimates on
flipped pixels. A sample of val clips extracted that way passes when **both** hold:

(a) **F12 fits the flipped extraction better as stored than mirrored**, by a signer-clustered bootstrap lower bound
    above 0 (as on the other MediaPipe corpora). Per clip: F12's (step 60000) teacher-forced negative log-likelihood per
    part-valid code of the frozen tokenizer's codes (tokenizer ``tokens-rvq-d0b-r3d-d2`` step 5000, checked equal to
    F12's own tokenizer weights) under the clip's text, for ``mirror_state(clip)`` minus for the clip as stored; positive
    means stored fits better. Part-valid: a code counts where its part was observed (``motion_rvq.part_code_weights``).
(b) **The physical dominant slot is Right for at least 80% of signers** (signer 38, left-handed, reported separately
    and excluded). Per clip and state slot, on the served state (FK, ``canonical_skeleton.skeleton_positions``, frames
    where the arm is solved, ``compositional.side_tracks``): the wrist height above the shoulder (90th percentile) and
    the wrist path (mean frame-to-frame displacement relative to the shoulder), each needing 3 solved arm frames. An arm
    never solved counts as lowest and still (in these webcam framings the resting hand is below the frame). The clip's
    dominant slot is the one both cues pick; the clip is undecided when they disagree or neither arm is solved. A
    signer's dominant slot is the majority of their decided clips (a tie is undecided); the rule's denominator is the
    signers with a dominant slot.

(c) The same two measures on the existing un-mirrored states (``states-video-v1-unmirrored``) of the **same** clips,
    served exactly as the trainer serves them (round14-mixed-v1 records), for comparison, with the paired per-clip
    difference of (a) between the two.

(d) Report-only diagnostic of what (b) measures: the hand landmarker's detections are direct image evidence and
    equivariant under the flip, so per clip the image half whose detected hand is higher and moves more
    (``detector_active``) is read on the original extraction's raw landmarks and on the flipped one's; the report counts
    how often the flipped extraction's active half is the mirror of the original's (the flip took effect on the image
    evidence) and how often the skeleton slot of (b) stays the same anatomical slot across the flip (a slot measure that
    followed the signer would change slot with the pixels). Not part of the verdict.

**Serving.** Both states go through the trainer's path (``TextMotionDataset``: the record's usable channels, its trim
window, the layout of How2Sign's first training state, 24 fps). The un-mirrored state uses its record as it is. The
flipped state uses the same record with its own state and a trim window recomputed on it by the manifest builder's
rule and defaults (``build_semlex_manifest.trim_window``; the report checks that the rule reproduces the records'
windows on the un-mirrored states); a flipped clip whose rule finds no window keeps the record's window (counted).

Inputs: the flipped extraction's report(s) in their store (``--hflip-store dir:/path`` or ``r2``; ``--report`` keys, or
every report under ``--reports-prefix``), whose final results name the states and their hashes; the round14-mixed-v1
manifest (pinned SHA-256) for texts, signers and the un-mirrored states; the checkpoints. Only Sem-Lex val records are
read (anything else is refused).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

MIX_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round14-mixed-v1/manifest.json"
MIX_SHA256 = "e3ee8982974fffc3def6bf6fd0a3a7569e28a775c6db98c5b6dbfd4b4ff79653"
PRIOR = "training-runs/tokens-rvq-d0b-prior-r12-f12/checkpoints/step-00060000.pt"
TOKENIZER = "training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt"
CORPUS = "semlex-text-v1"
TEMPLATE_CORPUS = "how2sign-two-view-text-v1"
FINAL = ("converted", "resumed", "already_present")
TRIM = dict(threshold=.1, margin=.25, min_tracked=.3, min_seconds=.5)   # build_semlex_manifest's defaults
LEFT_HANDED = ("38",)
MIN_ARM_FRAMES = 3
RIGHT_SHARE = .8
BOOTSTRAP = 4000
_W: dict = {}


# ------------------------------------------------------------------------------------------------------- statistics

def cluster_bootstrap(values, groups, reps: int = BOOTSTRAP, seed: int = 0) -> dict:
    """Mean and 95% interval of ``values``, resampling whole groups (signers) with replacement."""
    values = np.asarray(values, dtype=np.float64)
    by: dict = {}
    for v, g in zip(values, groups):
        by.setdefault(g, []).append(v)
    arrays = [np.asarray(by[g]) for g in sorted(by)]
    rng = np.random.default_rng(seed)
    means = np.array([np.concatenate([arrays[i] for i in pick]).mean()
                      for pick in rng.integers(0, len(arrays), (reps, len(arrays)))])
    return dict(mean=float(values.mean()), lo=float(np.quantile(means, .025)), hi=float(np.quantile(means, .975)),
                clips=int(len(values)), signers=len(arrays), positive=int((values > 0).sum()))


def slot_cues(state) -> dict:
    """Per state slot: solved arm frames, wrist height p90 above the shoulder, mean wrist path relative to it."""
    from signtranslator.generation.canonical_skeleton import skeleton_positions
    from signtranslator.generation.compositional import side_tracks
    joints, pos, _ = skeleton_positions(state)
    tracks = side_tracks(state)
    out = {}
    for side in ("Left", "Right"):
        arm = np.asarray(tracks[side][0], dtype=bool)
        rel = pos[:, joints.index(f"{side}Hand")] - pos[:, joints.index(f"{side}Shoulder")]
        cue = dict(arm_frames=int(arm.sum()), arm_tracked=float(arm.mean()), height_p90=None, path=None)
        if arm.sum() >= MIN_ARM_FRAMES:
            cue["height_p90"] = float(np.quantile(rel[arm, 1], .9))
            pairs = arm[1:] & arm[:-1]
            if pairs.any():
                cue["path"] = float(np.linalg.norm(np.diff(rel, axis=0), axis=1)[pairs].mean())
        out[side] = cue
    return out


def dominant_slot(cues: dict) -> str | None:
    """The slot both cues pick (an unsolved arm is lowest and still), or None."""
    def pick(name, absent):
        a = cues["Left"][name] if cues["Left"][name] is not None else absent
        b = cues["Right"][name] if cues["Right"][name] is not None else absent
        if a == b:
            return None
        return "Right" if b > a else "Left"
    if cues["Left"]["height_p90"] is None and cues["Right"]["height_p90"] is None:
        return None
    height, path = pick("height_p90", -np.inf), pick("path", 0.)
    return height if height is not None and height == path else None


def detector_sides(clip) -> dict:
    """Per image half (by the detected wrist's image x): frames with a detected hand there, the median wrist image y
    (smaller is higher) and the mean frame-to-frame wrist path over consecutive detected frames."""
    frames = len(clip.times)
    track = {half: np.full((frames, 2), np.nan) for half in ("image_left", "image_right")}
    for t in range(frames):
        for k in np.flatnonzero(np.asarray(clip.hands_found[t], dtype=bool)):
            point = np.asarray(clip.hands_image[t, k, 0], dtype=np.float64)
            track["image_left" if point[0] < .5 else "image_right"][t] = point
    out = {}
    for half, xy in track.items():
        ok = ~np.isnan(xy[:, 0])
        pairs = ok[1:] & ok[:-1]
        out[half] = dict(frames=int(ok.sum()), y=float(np.median(xy[ok, 1])) if ok.any() else None,
                         path=float(np.linalg.norm(np.diff(xy, axis=0), axis=1)[pairs].mean())
                         if pairs.sum() >= 2 else None)
    return out


def detector_active(sides: dict) -> str | None:
    """The image half whose detected hand is higher and moves more (None when they disagree, or a half has too few
    detections to compare); a half with no detection at all loses to one with detections."""
    a, b = sides["image_left"], sides["image_right"]
    if a["y"] is None or b["y"] is None:
        return None if a["y"] is None and b["y"] is None else ("image_right" if a["y"] is None else "image_left")
    if a["path"] is None or b["path"] is None:
        return None
    height = "image_left" if a["y"] < b["y"] else "image_right"
    path = "image_left" if a["path"] > b["path"] else "image_right"
    return height if height == path else None


MIRROR_HALF = {"image_left": "image_right", "image_right": "image_left", None: None}
MIRROR_SLOT = {"Left": "Right", "Right": "Left", None: None}


def diagnostic_summary(rows) -> dict:
    both = [r for r in rows if r["detector"]["original"] and r["detector"]["flipped"]]
    pairs = [(MIRROR_SLOT[r["unmirrored"]["dominant"]], r["flipped"]["dominant"]) for r in rows]
    decided = [(a, b) for a, b in pairs if a and b]
    counts: dict = {}
    for r in rows:
        k = str(r["detector"]["original"])
        counts[k] = counts.get(k, 0) + 1
    return dict(detector_flip_equivariant=sum(r["detector"]["flipped"] == MIRROR_HALF[r["detector"]["original"]]
                                              for r in both), detector_both_decided=len(both),
                detector_active_half_original=dict(sorted(counts.items())),
                slot_same_across_flip=sum(a == b for a, b in decided), slot_both_decided=len(decided),
                note="the original extraction's slot is the mirror of the un-mirrored state's (flip_landmarks); a "
                     "slot that stays the same across the pixel flip follows the estimator, not the signer")


def signer_slots(rows, key: str) -> dict:
    """Per signer: the majority dominant slot over decided clips (None on a tie or no decided clip), with counts."""
    by: dict = {}
    for r in rows:
        by.setdefault(r["signer"], []).append(r[key]["dominant"])
    out = {}
    for signer, slots in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0])):
        right, left = slots.count("Right"), slots.count("Left")
        out[signer] = dict(slot="Right" if right > left else "Left" if left > right else None, right=right, left=left,
                           undecided=slots.count(None))
    return out


def handedness_summary(rows, key: str) -> dict:
    slots = signer_slots(rows, key)
    ruled = {s: v for s, v in slots.items() if s not in LEFT_HANDED}
    decided = {s: v for s, v in ruled.items() if v["slot"] is not None}
    right = sum(v["slot"] == "Right" for v in decided.values())
    clips = [r[key]["dominant"] for r in rows if r["signer"] not in LEFT_HANDED]
    return dict(signers=len(ruled), signers_decided=len(decided), signers_right=right,
                right_share=right / len(decided) if decided else None,
                clips_right=clips.count("Right"), clips_left=clips.count("Left"), clips_undecided=clips.count(None),
                left_handed={s: slots[s] for s in LEFT_HANDED if s in slots}, per_signer=slots)


# ---------------------------------------------------------------------------------------------------------- scoring

def part_valid_scores(prior, tokenizer, tokens, mask, motion, loci):
    """Per row: summed log p over all valid codes, over part-valid codes, their counts, and per part (part-valid)."""
    import torch
    import torch.nn.functional as F
    from signtranslator.generation.motion_rvq import part_code_weights
    from signtranslator.generation.text_to_motion import batch_seconds, diffusion_targets
    cfg = prior.config
    with torch.no_grad():
        unit = diffusion_targets(cfg.tokenizer.motion, motion)
        _, codes, _ = tokenizer.quantize(tokenizer.encode(unit))
        valid = tokenizer.token_valid(motion.frame_valid)
        hidden, _, tmask = prior.encode(tokens, mask, loci)
        previous = torch.cat((torch.full_like(codes[:, :1], prior.K), codes[:, :-1]), 1)
        seconds = batch_seconds(motion).float()
        steps = seconds[:, ::cfg.tokenizer.step][:, :codes.shape[1]]
        steps = F.pad(steps, (0, codes.shape[1] - steps.shape[1]))
        duration = (seconds * motion.frame_valid).amax(1)
        h = prior.temporal_states(hidden, tmask, previous, steps, duration)
        weights = part_code_weights(tokenizer, cfg, motion, valid).double().numpy()
        target = codes[valid]
        log_p = prior.depth_logits(h[valid], target[:, :-1]).log_softmax(-1).gather(-1, target[..., None])[..., 0]
        log_p = log_p.double().numpy()
        rows = torch.arange(len(codes))[:, None].expand_as(valid)[valid].numpy()
    parts = len(tokenizer.parts)
    part = np.arange(log_p.shape[1]) % parts
    out = []
    for b in range(len(codes)):
        sel = rows == b
        lp, w = log_p[sel], weights[sel]
        out.append(dict(total=float(lp.sum()), codes=int(lp.size), pv_total=float((lp * w).sum()), pv_codes=float(w.sum()),
                        part_pv={p: (float((lp[:, part == j] * w[:, part == j]).sum()), float(w[:, part == j].sum()))
                                 for j, (p, _) in enumerate(tokenizer.parts)}))
    return out


def score(state, text: str) -> dict:
    """F12 NLL per code (all valid, part-valid, per part) of ``state`` under ``text`` and under the empty text."""
    import torch
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.generation.motion_rvq import rvq_sequence_log_likelihood
    from signtranslator.generation.motion_tokens import _empty_like
    from signtranslator.generation.text_to_motion import PAD, encode_texts
    from signtranslator.grammar_motion.loci_conditioning import state_loci
    prior, tokenizer = _W["prior"], _W["tokenizer"]
    t, _ = encode_texts([text])
    tokens = torch.cat((t, _empty_like(t)), 0)
    mask = tokens != PAD
    motion = collate_multichannel([state, state])
    loci = (torch.as_tensor(np.stack([state_loci(state)] * 2), dtype=torch.float32)
            if prior.config.locus_conditioning else None)
    rows = part_valid_scores(prior, tokenizer, tokens, mask, motion, loci)
    if _W.get("checked", 0) < 2:          # the scorer's totals against the library's (twice per process)
        ref = rvq_sequence_log_likelihood(prior, tokenizer, tokens, mask, motion, loci).double().numpy()
        if not np.allclose(ref, [r["total"] for r in rows], atol=1e-2, rtol=1e-5):
            raise AssertionError(f"scorer disagrees with rvq_sequence_log_likelihood: {ref} vs {rows}")
        _W["checked"] = _W.get("checked", 0) + 1
    text_row, empty_row = rows

    def per(row):
        return dict(nll=-row["total"] / max(row["codes"], 1), nll_pv=-row["pv_total"] / max(row["pv_codes"], 1),
                    codes=row["codes"], pv_codes=row["pv_codes"],
                    part_nll_pv={p: (-s / n if n else None) for p, (s, n) in row["part_pv"].items()})
    return dict(text=per(text_row), empty=per(empty_row))


def orientation(state, text: str) -> dict:
    """Stored against mirrored under F12 (mirrored minus stored, nats per code; positive: stored fits better), and the
    physical slot cues of the state as stored."""
    from signtranslator.pose.mirror import mirror_state
    stored = score(state, text)
    mirrored = score(mirror_state(state, sample_id=state.sample_id), text)
    diff = dict(pv_text=mirrored["text"]["nll_pv"] - stored["text"]["nll_pv"],
                all_text=mirrored["text"]["nll"] - stored["text"]["nll"],
                pv_empty=mirrored["empty"]["nll_pv"] - stored["empty"]["nll_pv"],
                part_pv_text={p: (None if stored["text"]["part_nll_pv"][p] is None or
                                  mirrored["text"]["part_nll_pv"][p] is None
                                  else mirrored["text"]["part_nll_pv"][p] - stored["text"]["part_nll_pv"][p])
                              for p in stored["text"]["part_nll_pv"]})
    cues = slot_cues(state)
    return dict(stored=stored, mirrored=mirrored, mirrored_minus_stored=diff, cues=cues, dominant=dominant_slot(cues),
                frames=int(len(state.timestamps)))


# ---------------------------------------------------------------------------------------------------------- loading

def make_store(spec: str):
    from convert_semlex_poses import make_store as make
    return make(spec)


def checkpoint_bytes(store, key: str, directory: Path) -> bytes:
    """A checkpoint's bytes, kept in ``directory`` under the SHA-256 of its key (fetched once per machine)."""
    path = Path(directory) / hashlib.sha256(key.encode()).hexdigest()
    if path.exists():
        return path.read_bytes()
    payload = store.get(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_bytes(payload)
    partial.replace(path)
    return payload


def load_models(store, directory: Path, prior_key: str, tokenizer_key: str) -> dict:
    """F12 (EMA weights) and the tokenizer (its EMA weights), which must equal F12's own ``tokenizer_state``; when F12
    records its tokenizer checkpoint's hash, the tokenizer's bytes must match it."""
    import torch
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPrior, RVQPriorConfig
    info = {}
    blobs = {}
    for name, key in (("prior", prior_key), ("tokenizer", tokenizer_key)):
        payload = checkpoint_bytes(store, key, directory)
        blobs[name] = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        info[name] = dict(key=key, sha256=hashlib.sha256(payload).hexdigest(), step=blobs[name].get("step"))
    ck, tk = blobs["prior"], blobs["tokenizer"]
    prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"]))
    prior.load_state_dict(ck.get("ema") or ck["model"])
    tokenizer = MotionRVQ(prior.config.tokenizer)
    weights = tk.get("ema") or tk["model"]
    tokenizer.load_state_dict(weights)
    own = ck["tokenizer_state"]
    same = set(own) == set(weights) and all(torch.equal(own[k], weights[k]) for k in own)
    if not same:
        raise SystemExit(f"{tokenizer_key} is not the tokenizer F12 was trained on (its weights differ)")
    recorded = ck.get("tokenizer_sha256")
    if recorded and ck.get("tokenizer_key") == tokenizer_key and recorded != info["tokenizer"]["sha256"]:
        raise SystemExit(f"{tokenizer_key}: bytes differ from the hash F12 recorded for its tokenizer")
    info.update(tokenizer_equals_prior_tokenizer_state=same, prior_tokenizer_key=ck.get("tokenizer_key"),
                prior_tokenizer_sha256=recorded)
    prior.eval()
    tokenizer.eval()
    return dict(prior=prior, tokenizer=tokenizer, info=info)


def hflip_results(store, keys) -> tuple[dict, list]:
    """video_id -> final result of the flipped extraction (the last report wins), and the reports read. Every report
    must be a flipped Sem-Lex val extraction."""
    from signtranslator.data_engineering.video_landmarks import HFLIP_METHOD
    results, read = {}, []
    for key in keys:
        payload = store.get(key)
        report = json.loads(payload)
        if report.get("hflip") is not True or HFLIP_METHOD not in report.get("inference_method", ""):
            raise SystemExit(f"{key}: not a flipped-frame extraction report")
        if report.get("split") != "val":
            raise SystemExit(f"{key}: split {report.get('split')!r}; the gate reads Sem-Lex val only")
        read.append(dict(key=key, sha256=hashlib.sha256(payload).hexdigest(), started=report.get("started"),
                         status_counts=report.get("status_counts"), states_prefix=report.get("states_prefix")))
        for r in report["results"]:
            if r.get("status") in FINAL and r.get("state_sha256"):
                results[r["video_id"]] = r
    return results, read


def _init(spec: dict) -> None:
    import warnings
    warnings.simplefilter("ignore")            # library deprecation chatter on a report-only run
    import torch
    torch.set_num_threads(1)
    from signtranslator.data_engineering.corpus_manifest import ContentCache
    from train_motion_tokens import layout_template
    reference, hflip = make_store(spec["store"]), make_store(spec["hflip_store"])
    cache = ContentCache(Path(spec["cache"]), 16 * 2 ** 30)
    manifest = spec["manifest"]
    _W.update(reference=reference, hflip=hflip, cache=cache, hflip_keys=set(spec["hflip_keys"]))
    _W["template"] = layout_template(manifest, TEMPLATE_CORPUS, cache, fetch)
    _W.update(load_models(reference, Path(spec["cache"]) / "checkpoints", spec["prior"], spec["tokenizer"]))


def fetch(key: str) -> bytes:
    return (_W["hflip"] if key in _W["hflip_keys"] else _W["reference"]).get(key)


def serve(record: dict):
    """The record's state exactly as the trainer serves it (one-record ``TextMotionDataset``, val, 24 fps, template)."""
    from signtranslator.data.text_motion_dataset import TextMotionDataset
    data = TextMotionDataset(dict(records=[record]), partition="val", cache=_W["cache"], fetch=fetch, max_seconds=20.,
                             fps=24., template=_W["template"])
    if len(data) != 1:
        raise ValueError(f"{record['sign']}: not servable as a val record")
    return data[0]


def raw_state(key: str, sha256: str):
    from signtranslator.pose.multichannel import MultichannelMotion
    import tempfile
    payload = _W["cache"].get(key, sha256, fetch)
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "s.npz"
        path.write_bytes(payload)
        return MultichannelMotion.load(path, expected_sha256=sha256)


def raw_landmarks(store, key: str, sha256: str):
    from signtranslator.data_engineering.video_landmarks import load_raw_landmarks
    return load_raw_landmarks(store.get(key), expected_sha256=sha256)


def clip_job(job) -> dict:
    record, result = job
    from build_semlex_manifest import trim_window
    started = time.monotonic()
    detector = dict(original=detector_active(detector_sides(raw_landmarks(
                        _W["reference"], record["source"]["landmarks_key"], record["source"]["landmarks_sha256"]))),
                    flipped=detector_active(detector_sides(raw_landmarks(
                        _W["hflip"], result["landmarks_key"], result["landmarks_sha256"]))))
    unmirrored_record = record
    reproduced, _ = trim_window(raw_state(record["continuous"]["state_key"], record["continuous"]["state_sha256"]),
                                **TRIM)                      # the builder trims the stored state, before any masking
    window, reason = trim_window(raw_state(result["state_key"], result["state_sha256"]), **TRIM)
    flipped_record = json.loads(json.dumps(record))
    flipped_record["continuous"].update(state_key=result["state_key"], state_sha256=result["state_sha256"],
                                        window_seconds=list(window) if window is not None
                                        else record["continuous"]["window_seconds"])
    flipped_record.pop("mirror", None)
    text, state_u = serve(unmirrored_record)
    text_f, state_f = serve(flipped_record)
    assert text == text_f == record["text"]
    rec_window = record["continuous"].get("window_seconds")
    return dict(sign=record["sign"], video_id=record["source"]["video_id"], signer=record["source"]["signer_id"],
                text=text, flipped_state_sha256=result["state_sha256"],
                unmirrored_state_sha256=record["continuous"]["state_sha256"],
                window=dict(record=rec_window, flipped=None if window is None else list(window),
                            flipped_rule=reason, flipped_fallback=window is None,
                            rule_reproduces_record=reproduced is not None and rec_window is not None
                            and bool(np.allclose(reproduced, rec_window, atol=1e-3))),
                flipped=orientation(state_f, text), unmirrored=orientation(state_u, text), detector=detector,
                seconds=round(time.monotonic() - started, 2))


# -------------------------------------------------------------------------------------------------------------- run

def summarise(rows: list) -> dict:
    signers = [r["signer"] for r in rows]
    out = {}
    for key in ("flipped", "unmirrored"):
        diffs = {m: [r[key]["mirrored_minus_stored"][m] for r in rows] for m in ("pv_text", "all_text", "pv_empty")}
        parts = sorted(rows[0][key]["mirrored_minus_stored"]["part_pv_text"])
        out[key] = dict(likelihood={m: cluster_bootstrap(v, signers) for m, v in diffs.items()},
                        likelihood_per_part={p: float(np.mean([v for r in rows if (v := r[key]["mirrored_minus_stored"]
                                                                                     ["part_pv_text"][p]) is not None]))
                                             for p in parts},
                        handedness=handedness_summary(rows, key))
    paired = [r["flipped"]["mirrored_minus_stored"]["pv_text"] - r["unmirrored"]["mirrored_minus_stored"]["pv_text"]
              for r in rows]
    out["paired_flipped_minus_unmirrored_pv_text"] = cluster_bootstrap(paired, signers)
    out["diagnostic"] = diagnostic_summary(rows)
    a = out["flipped"]["likelihood"]["pv_text"]
    b = out["flipped"]["handedness"]
    out["gate"] = dict(likelihood_pass=a["lo"] > 0., handedness_pass=b["right_share"] is not None
                       and b["right_share"] >= RIGHT_SHARE,
                       rule=f"(a) flipped mirrored-minus-stored part-valid NLL/code, signer-clustered 95% lower bound "
                            f"> 0; (b) Right dominant slot for >= {RIGHT_SHARE:.0%} of signers with a decided slot "
                            f"(signers {', '.join(LEFT_HANDED)} reported separately)")
    out["gate"]["verdict"] = "PASS" if out["gate"]["likelihood_pass"] and out["gate"]["handedness_pass"] else "FAIL"
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hflip-store", required=True, help="'dir:/path' or 'r2': where the flipped extraction is")
    p.add_argument("--report", action="append", default=[], help="a flipped extraction report key (repeatable)")
    p.add_argument("--reports-prefix", help="every report under this prefix (e.g. <states prefix>/reports/)")
    p.add_argument("--store", default="r2", help="manifest, un-mirrored states and checkpoints")
    p.add_argument("--manifest", default=f"{MIX_KEY}@{MIX_SHA256}", help="KEY@SHA256 (round14-mixed-v1)")
    p.add_argument("--prior", default=PRIOR)
    p.add_argument("--tokenizer", default=TOKENIZER)
    p.add_argument("--cache", required=True, help="local content cache directory")
    p.add_argument("--workers", type=int, default=1, help="processes (each loads the models); 1: this process")
    p.add_argument("--limit", type=int, help="the first N clips (by video id) only (smoke)")
    p.add_argument("--out", required=True, help="the local JSON report")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    hflip_store, store = make_store(args.hflip_store), make_store(args.store)
    keys = list(args.report)
    if args.reports_prefix:
        keys += sorted(k for k in hflip_store.list(args.reports_prefix) if k.endswith(".json"))
    if not keys:
        raise SystemExit("no flipped extraction report (--report or --reports-prefix)")
    results, read = hflip_results(hflip_store, keys)
    key, _, sha = args.manifest.partition("@")
    payload = store.get(key)
    if sha and hashlib.sha256(payload).hexdigest() != sha:
        raise SystemExit(f"{key}: manifest bytes differ from {sha}")
    manifest = json.loads(payload)
    records = {r["source"]["video_id"]: r for r in manifest["records"]
               if r.get("corpus") == CORPUS and r.get("partition") == "val"}
    jobs, missing = [], []
    for video_id in sorted(results):
        record = records.get(video_id)
        if record is None:
            missing.append(video_id)
            continue
        if record["partition"] != "val" or record["source"].get("semlex_split") != "val":
            raise SystemExit(f"{video_id}: not a Sem-Lex val record")
        jobs.append((record, results[video_id]))
    if args.limit:
        jobs = jobs[:args.limit]
    if not jobs:
        raise SystemExit("no flipped clip has a Sem-Lex val record in the manifest")
    spec = dict(store=args.store, hflip_store=args.hflip_store, cache=args.cache, manifest=manifest, prior=args.prior,
                tokenizer=args.tokenizer, hflip_keys=sorted(r["state_key"] for _, r in jobs))
    clock = time.monotonic()
    _init(spec)                                  # also fetches the checkpoints once for the worker processes
    info = _W["info"]

    def show(n, r):
        print(n, r["video_id"], r["signer"], "flipped %+.3f %s | unmirrored %+.3f %s" % (
            r["flipped"]["mirrored_minus_stored"]["pv_text"], r["flipped"]["dominant"],
            r["unmirrored"]["mirrored_minus_stored"]["pv_text"], r["unmirrored"]["dominant"]), flush=True)
    rows = []
    if args.workers <= 1:
        for n, job in enumerate(jobs):
            rows.append(clip_job(job))
            show(n, rows[-1])
    else:
        _W.clear()                               # free this process's copy of the models
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init, initargs=(spec,)) as pool:
            for n, row in enumerate(pool.map(clip_job, jobs)):
                rows.append(row)
                show(n, row)
    report = dict(gate="semlex-hflip-gate-v1", script="scripts/semlex_hflip_gate.py", reports=read,
                  manifest=dict(key=key, sha256=hashlib.sha256(payload).hexdigest()), models=info, trim=TRIM,
                  clips=len(rows), signers=len({r["signer"] for r in rows}), not_in_manifest=missing,
                  window_checks=dict(rule_reproduces_record=sum(r["window"]["rule_reproduces_record"] for r in rows),
                                     flipped_fallback=sum(r["window"]["flipped_fallback"] for r in rows)),
                  wall_s=round(time.monotonic() - clock, 1), summary=summarise(rows), rows=rows)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    s = report["summary"]
    for name in ("flipped", "unmirrored"):
        lk, hd = s[name]["likelihood"]["pv_text"], s[name]["handedness"]
        print(f"{name}: mirrored-stored pv NLL/code {lk['mean']:+.3f} [{lk['lo']:+.3f}, {lk['hi']:+.3f}] "
              f"(stored better {lk['positive']}/{lk['clips']}); Right signers {hd['signers_right']}/"
              f"{hd['signers_decided']} decided of {hd['signers']}; left-handed {hd['left_handed']}")
    pr = s["paired_flipped_minus_unmirrored_pv_text"]
    d = s["diagnostic"]
    print(f"diagnostic: detector active half mirrored by the flip {d['detector_flip_equivariant']}/"
          f"{d['detector_both_decided']}; skeleton slot unchanged across the flip {d['slot_same_across_flip']}/"
          f"{d['slot_both_decided']}; original active half {d['detector_active_half_original']}")
    print(f"paired flipped - unmirrored {pr['mean']:+.3f} [{pr['lo']:+.3f}, {pr['hi']:+.3f}]; "
          f"GATE {s['gate']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
