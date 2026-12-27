"""Instrument L1 (fingerspelling recogniser on FSboard landmarks): sources, cache, dry run, smoke, train, validate.

    fingerspelling_l1.py sources  [--studies daun_v3 dmk_v3] [--require-complete]       list R2 source shards per set
    fingerspelling_l1.py cache    [--studies ...] [--workers 6] [--allow-partial]         R2: shards -> cache-v1 (write-once)
    fingerspelling_l1.py dry-run  --shards LOCAL_TRAIN.arrow... [--out FILE]               local train shards: counts only
    fingerspelling_l1.py smoke    --config C (--cache-keys K... | --local-shards P...) [--device cpu]
    fingerspelling_l1.py train    --config C --run RUN [--device cuda] [--allow-partial]
    fingerspelling_l1.py validate --config C --run RUN --declared-sha SHA [--device cuda]
    fingerspelling_l1.py grade    --run RUN                                                refuses unless every stored prerequisite holds
    fingerspelling_l1.py start    --config C --run RUN                                     the run's start marker (write-once)
    fingerspelling_l1.py upload-log --file F --key K

Model and features: ``signtranslator/models/fingerspelling_ctc.py`` and
``signtranslator/data_engineering/fingerspelling_features.py``; data: ``signtranslator/data_engineering/fsboard.py``;
config: ``configs/fingerspelling/l1_v1.json``; rule (thresholds, DRAFT until declared):
``reports/fingerspelling_instrument_rule.md``. The cross-domain set (G5) is built by ``scripts/fingerspelling_g5.py``.

**Which data each command reads.** ``train``, ``smoke`` and ``dry-run`` read FSboard *train* shards only (dev is a
hashed subset of train signers). ``train`` checks that no train/dev signer is a test signer from the test cache files'
JSON index alone (no test landmark is decompressed). Only ``validate`` reads test landmarks, and it refuses to run
unless the rule file is declared and its SHA-256 matches.

**What the log carries.** Counts, steps, elapsed time and status only. Losses, error rates and per-letter figures go to
files (``metrics.jsonl``, checkpoints, ``validation.json``) uploaded write-once under
``training-runs/fingerspelling-l1-v1/runs/<run>/``.

**Write-once.** Every R2 object is created with a conditional put; an existing object is never replaced (a different
payload under an existing key stops the job).

**Determinism.** CUDA's CTC loss backward is not deterministic (atomic adds), so a rerun of training is not bit-identical;
the declared checkpoint is the stored one, and ``validate`` (inference only) is repeatable.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

RUN_PREFIX = "training-runs/fingerspelling-l1-v1"
RULE_FILE = ROOT / "reports" / "fingerspelling_instrument_rule.md"
G5_KEY = "acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/fingerspelling-g5-v1/spans.npz"
TARGET_RATE = 2.4            # letters per second of the authored build
MIN_SLOW_STRETCH = 1.25      # G4 scores only clips slowed at least this much
MIN_G5_LETTERS = 300
#: Near-miss letter sets reported for the authored renders (rule section 5): handshapes a reader can confuse.
NEAR_MISS_SETS = ("mn", "aste", "uvr", "kv")


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


def load_config(path) -> dict:
    return json.loads(Path(path).read_text())


def r2_store():
    from signtranslator.data.text_motion_dataset import R2Store
    return R2Store(os.environ)


def put_or_fail(store, key: str, payload: bytes) -> str:
    status = FSB.put_once(store, key, payload)
    if status == "exists_different":
        raise SystemExit(f"ALERT {key} exists with different content: not overwritten")
    return status


def cache_prefix(study: str, split: str, root: str | None = None) -> str:
    """R2 prefix of a study's cache files; ``root`` (v2 Route A: the competition data's private prefix) overrides
    FSboard's."""
    return f"{root or FSB.FSBOARD_PREFIX}/{FSB.CACHE_VERSION}/{study}/{split}/"


# ---- sources and cache ----------------------------------------------------------------------------------------------

def list_sources(store, studies) -> list[str]:
    keys = []
    for study in studies:
        for key in store.list(f"{FSB.FSBOARD_PREFIX}/{study}/landmarks/"):
            try:
                FSB.parse_shard_name(key.rsplit("/", 1)[-1])
            except ValueError:
                continue
            keys.append(key)
    return sorted(keys)


def complete_sets(names) -> dict:
    """Per ``study-split``: shards held, shards expected (the ``-of-N`` count) and whether the set is complete."""
    groups = {}
    for n in names:
        m = FSB.parse_shard_name(n)
        g = groups.setdefault(f"{m['study']}-{m['split']}", dict(count=m["count"], held=set()))
        if g["count"] != m["count"]:
            raise ValueError(f"{n}: shard count {m['count']} differs from {g['count']}")
        g["held"].add(m["index"])
    return {k: dict(held=len(v["held"]), expected=v["count"], complete=v["held"] == set(range(v["count"])))
            for k, v in sorted(groups.items())}


def sets_complete(sets: dict, studies, splits) -> bool:
    """Every (study, split) source set that exists is complete (rule section 2.2). ``train`` must exist for every study;
    any other split (``test``) must exist for at least one study, and only studies that have it are checked (FSboard's
    dmk_v3 collection has no test split by design)."""
    for sp in splits:
        if sp == "train":
            if not all(sets.get(f"{st}-train", {}).get("complete", False) for st in studies):
                return False
        else:
            present = [sets[f"{st}-{sp}"] for st in studies if f"{st}-{sp}" in sets]
            if not present or not all(g.get("complete", False) for g in present):
                return False
    return True


def cmd_sources(args) -> int:
    store = r2_store()
    names = [k.rsplit("/", 1)[-1] for k in list_sources(store, args.studies)]
    sets = complete_sets(names) if names else {}
    log(f"{len(names)} source shards;", json.dumps(sets))
    if args.require_complete and not sets_complete(sets, args.studies, ("train", "test")):
        log("ALERT the FSboard source set is incomplete")
        return 1
    return 0


def _cache_one(key: str) -> dict:
    store = r2_store()
    name = key.rsplit("/", 1)[-1]
    target = FSB.cache_key(name)
    if store.exists(target):
        return dict(key=name, status="present")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        store.s3.download_file(store.bucket, key, str(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        clips = list(FSB.iter_shard(path))
    status = put_or_fail(store, target, FSB.pack_clips(clips, name, digest))
    return dict(key=name, status=status, clips=len(clips))


def cmd_cache(args) -> int:
    store = r2_store()
    sources = list_sources(store, args.studies)
    sets = complete_sets([k.rsplit("/", 1)[-1] for k in sources]) if sources else {}
    log(f"{len(sources)} source shards listed;", json.dumps(sets))
    if not args.allow_partial and not sets_complete(sets, args.studies, ("train", "test")):
        log("ALERT the FSboard source set is incomplete: nothing cached")
        return 1
    done = dict(written=0, present=0, already_present=0)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(_cache_one, sources):
            done[result["status"]] = done.get(result["status"], 0) + 1
            log("cache", result["key"], result["status"], result.get("clips", ""))
    log("cache done", json.dumps(done))
    return 0


# ---- corpus ---------------------------------------------------------------------------------------------------------

@dataclass
class Entry:
    shard: int
    clip: int
    split: str
    signer: str       # study-prefixed signer key (FSboard) or the source's signer (G5)
    prompt: str
    ids: list
    frames: int       # at TARGET_FPS, from the nominal rate (an estimate used by filters and batching)


#: Persons who never train in v2: fsboard:0ba8 (the 281 diagnosis videos; diagnostic only, used for feature decisions)
#: and fsboard:0bea (the declared G0 signer: the train-split signer with public videos and the most same-clip copies).
PARITY_PERSONS = ("fsboard:0ba8", "fsboard:0bea")


class RouteRules:
    """Who a record is and which split it falls in, for the training source (v1: neither keys nor exclusions)."""

    def __init__(self, route=None, excluded=(), person_map=None, global_keys=False, bad_prompts=(), test_salt=None,
                 test_fraction=0., heldout_phrase_unseen=False):
        self.route, self.excluded, self.person_map = route, set(excluded), dict(person_map or {})
        self.global_keys, self.bad_prompts = global_keys, set(bad_prompts)
        self.test_salt, self.test_fraction = test_salt, float(test_fraction)
        self.heldout_phrase_unseen = heldout_phrase_unseen

    def person(self, rec, key):
        if key in self.person_map:
            return self.person_map[key]
        return f"fsboard:{rec['signer_id']}" if self.global_keys and rec.get("study") in FSB.STUDIES else key

    def is_test(self, who) -> bool:
        return bool(self.test_salt) and FSB.is_held_out(who, self.test_salt, self.test_fraction)

    def split(self, dataset_split, who) -> str:
        split = FSB.assign_split(dataset_split, who)
        if split in ("train", "dev") and self.is_test(who):
            split = "test"
        return split


def _read_json(path):
    return json.loads(Path(path).read_text())


def route_rules(d: dict) -> RouteRules:
    """The training-source rules of a data config. ``route: "A"`` (v2, competition landmarks) **requires** the person
    map, the exclusion lists with the parity person, the held-out prompt hashes and a test salt and fraction: a missing
    one is a hard error, never a silent default."""
    route = d.get("route")
    if route == "A":
        missing = [k for k in ("signer_map", "exclude_signers", "exclude_prompt_hashes", "test_salt", "test_fraction")
                   if not d.get(k)]
        if missing:
            raise ValueError(f"route A needs {missing}")
        if d.get("person_keys") != "global" or not d.get("heldout_phrase_unseen"):
            raise ValueError("route A needs person_keys 'global' and heldout_phrase_unseen true")
    excluded = set(_read_json(d["exclude_signers"])) if d.get("exclude_signers") else set()
    excluded |= set(d.get("exclude_persons", ()))          # inline person keys (Route B: the parity person)
    if route in ("A", "B") and not set(PARITY_PERSONS) <= excluded:
        raise ValueError(f"route {route} must exclude the parity persons {PARITY_PERSONS}")
    return RouteRules(route=route, excluded=excluded,
                      person_map=_read_json(d["signer_map"]) if d.get("signer_map") else {},
                      global_keys=d.get("person_keys") == "global",
                      bad_prompts=_read_json(d["exclude_prompt_hashes"]) if d.get("exclude_prompt_hashes") else (),
                      test_salt=d.get("test_salt"), test_fraction=d.get("test_fraction", 0.),
                      heldout_phrase_unseen=bool(d.get("heldout_phrase_unseen")))


def assert_route_a_entries(entries, rules: RouteRules) -> None:
    """Route A's explicit protections, checked on the entries themselves (not only by construction): no train/dev entry
    belongs to a test person, an excluded or parity person, or an unmapped participant."""
    for e in entries:
        if e.split in ("train", "dev"):
            if rules.is_test(e.signer):
                raise AssertionError(f"a test person is in {e.split}: {e.signer}")
            if e.signer in rules.excluded or e.signer in PARITY_PERSONS:
                raise AssertionError(f"an excluded person is in {e.split}: {e.signer}")
            if not e.signer.startswith("fsboard:"):
                raise AssertionError(f"an unmapped participant is in {e.split}: {e.signer}")


class Corpus:
    """Cached shards held in memory and the clips usable for CTC (filters counted, never silent).

    ``fixed_split``: every clip gets this split (the G5 set, which has no FSboard split). ``stretch_min`` /
    ``stretch_max``: the time-stretch range augmentation may apply; a clip must stay CTC-feasible at the shortest and
    within ``max_frames`` at the longest."""

    def __init__(self, payloads, splits, data_cfg: dict, stretch_max: float = 1.0, stretch_min: float = 1.0,
                 fixed_split: str | None = None, keep_all: bool = False):
        """``keep_all`` (gate sets read whole, e.g. FLEURS): no clip is filtered (empty prompts, long or hand-scarce
        clips are kept; the reader windows long ones). A ``fixed_split`` corpus (FLEURS, G5) never applies the training
        exclusions or the test hash: those govern the training source only."""
        self.shards = [FSB.CachedShard.from_bytes(p) for p in payloads]
        self.entries: list[Entry] = []
        self.max_frames = data_cfg.get("max_frames", 768)
        self.keep_all = keep_all
        self.min_present_share = float(data_cfg.get("min_present_share", 0.25))
        self.lowpass_hz = data_cfg.get("lowpass_hz")
        # v2 (DRAFT): "features": "v2" and the released-layout policy. v1 configs carry neither key and are unchanged.
        self.version = data_cfg.get("features", "v1")
        self.joints = int(data_cfg.get("joints", 21))
        self.release_layout = data_cfg.get("release_layout", "as_is" if self.version == "v1" else "refuse")
        if self.release_layout not in ("as_is", "refuse", "recover"):
            raise ValueError(f"release_layout {self.release_layout!r}")
        if self.release_layout == "recover" and self.joints > FSB.RELEASED_RECOVERABLE["right_hand"]:
            raise ValueError("recovering the release keeps hand joints 0-6 only: set joints <= 7")
        self.dropped = dict(split=0, too_long=0, ctc_infeasible=0, hand_scarce=0, empty_prompt=0, chars_dropped=0,
                            excluded_signer=0, excluded_prompt=0, heldout_phrase_seen_in_train=0)
        training_source = fixed_split is None
        rules = route_rules(data_cfg) if training_source else RouteRules()
        self.rules = rules
        min_present = data_cfg.get("min_present_share", 0.25)
        candidates = []
        for s, shard in enumerate(self.shards):
            for i, rec in enumerate(shard.index["clips"]):
                key = FSB.record_key(rec)
                who = rules.person(rec, key)
                if key in rules.excluded or who in rules.excluded:
                    self.dropped["excluded_signer"] += 1
                    continue
                if rules.bad_prompts and FSB.prompt_hash(rec["prompt"]) in rules.bad_prompts:
                    self.dropped["excluded_prompt"] += 1
                    continue
                split = fixed_split or rules.split(rec["split"], who)
                candidates.append((s, i, rec, who, split))
        # dev and test keep ONLY phrases never seen in training (by hash); training keeps every phrase (the
        # coordinator's decision: the same protection against memorised phrases, ~2.7x more training data). "Seen" means
        # any train-split candidate of the training source, before the clip filters (the conservative side).
        self.train_phrase_keys = {FSB.phrase_key(rec["prompt"]) for _, _, rec, _, sp in candidates if sp == "train"}
        train_prompts = self.train_phrase_keys if rules.heldout_phrase_unseen else set()
        for s, i, rec, who, split in candidates:
            if split not in splits:
                self.dropped["split"] += 1
                continue
            if split != "train" and train_prompts and FSB.phrase_key(rec["prompt"]) in train_prompts:
                self.dropped["heldout_phrase_seen_in_train"] += 1
                continue
            ids, dropped = encode_prompt(rec["prompt"])
            self.dropped["chars_dropped"] += dropped
            frames = int(round((rec["frames"] - 1) / rec["fps"] * FF.TARGET_FPS)) + 1 if rec["fps"] > 0 else 0
            if not keep_all:
                if not ids:
                    self.dropped["empty_prompt"] += 1
                    continue
                if frames * stretch_max > self.max_frames:
                    self.dropped["too_long"] += 1
                    continue
                if frames * stretch_min < ctc_min(ids):
                    self.dropped["ctc_infeasible"] += 1
                    continue
                if max(rec["left_frames"], rec["right_frames"]) < min_present * rec["frames"]:
                    self.dropped["hand_scarce"] += 1
                    continue
                if self.version == "v2" and max(rec["left_frames"], rec["right_frames"]) * FF.TARGET_FPS / max(
                        rec["fps"], 1e-9) < ctc_min(ids):
                    self.dropped["hand_frames_below_target"] = self.dropped.get("hand_frames_below_target", 0) + 1
                    continue
            self.entries.append(Entry(s, i, split, who, rec["prompt"].lower(), ids, frames))
        if training_source and rules.route == "A":
            assert_route_a_entries(self.entries, rules)

    def landmarks(self, e: Entry):
        rec, pose, left, right = self.shards[e.shard].clip(e.clip)
        if self.release_layout != "as_is":
            pose, left, right = release_policy(pose, left, right, self.release_layout)
        return rec, pose, left, right, self.shards[e.shard].times(e.clip)

    def features(self, e: Entry, use_z: bool = False, rng=None, aug: dict | None = None, control: str | None = None,
                 stretch: float = 1.0, truncate: bool = True):
        rec, pose, left, right, times = self.landmarks(e)
        if aug is not None and rng is not None and rng.random() < aug.get("p", 1.0):
            pose, left, right, stretch = augment(pose, left, right, rec["width"], rec["height"], aug, rng)
        if control is not None:
            pose, left, right = apply_control(control, pose, left, right, rng or np.random.default_rng(0))
        if self.version == "v2":
            x, _ = FF.features_v2(pose, left, right, rec["width"], rec["height"], rec["fps"], stretch=stretch,
                                  times=times, joints=self.joints, lowpass_hz=self.lowpass_hz)
        else:
            x, _ = FF.features(pose, left, right, rec["width"], rec["height"], rec["fps"], stretch=stretch, use_z=use_z,
                               times=times)
        return x if (self.keep_all or not truncate) else x[:self.max_frames]

    def input_dim(self, use_z: bool = False) -> int:
        return FF.feature_dim_v2(self.joints) if self.version == "v2" else FF.feature_dim(use_z)

    def present_frames(self, e: Entry) -> int:
        """Frames (at TARGET_FPS, unstretched) on which the spelling hand is present."""
        x = self.features(e)
        sl = FF.feature_slices_v2(self.joints) if self.version == "v2" else FF.feature_slices(False)
        return int(x[:, sl["present"]].sum())


def release_policy(pose, left, right, policy: str):
    """FSboard's released layout (fsboard.py, "the released-layout defect"): ``refuse`` raises on it; ``recover``
    rebuilds the surviving true points (pose 0-8, hand joints 0-6; the rest NaN). Clips already in the true layout
    (our extractor: renders, G5, re-extracted video) pass unchanged under both."""
    if policy == "refuse":
        for a, what in ((pose, "pose"), (left, "left hand"), (right, "right hand")):
            FSB.require_true_layout(a, what)
        return pose, left, right
    out = []
    for k, (a, n) in enumerate(((pose, FSB.RELEASED_RECOVERABLE["pose"]), (left, 7), (right, 7))):
        share = FSB.release_layout_share(a)
        if share is not None and 0.01 < share <= 0.99:
            raise ValueError(f"mixed layout ({share:.0%} of frames in the released layout): refused")
        if share is not None and share > 0.99:
            if k == 0:                       # pose keeps its 25 slots (only 0-8 are read by v2), the rest NaN
                b = np.full_like(a, np.nan)
                b[:, :n] = FSB.recover_released(a, n)
            else:                            # hands become (T, 7, 3): "present" then means joints 0-6 detected
                b = FSB.recover_released(a, n)
            a = b
        out.append(a)
    if out[1].shape[1] != out[2].shape[1]:   # one slot recovered, the other empty (no frame to test): match widths
        n = min(out[1].shape[1], out[2].shape[1])
        out[1], out[2] = out[1][:, :n], out[2][:, :n]
    return tuple(out)


def encode_prompt(text):
    from signtranslator.models.fingerspelling_ctc import encode
    return encode(text)


def ctc_min(ids):
    from signtranslator.models.fingerspelling_ctc import ctc_min_frames
    return ctc_min_frames(ids)


def augment(pose, left, right, width, height, aug: dict, rng):
    """Random similarity transform in pixel space (scale, rotation, shift), small hand jitter, hand-drop spans and a
    time-stretch factor (returned, applied by the feature resampler). Inputs are not modified."""
    s = rng.uniform(*aug["scale"])
    a = math.radians(rng.uniform(-aug["rotate_degrees"], aug["rotate_degrees"]))
    shift = rng.uniform(-aug["shift"], aug["shift"], size=2) * width
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * s
    centre = np.array([width / 2, height / 2])

    def move(arr):
        out = np.array(arr, dtype=np.float32)
        xy = out[..., :2] * np.array([width, height])
        xy = (xy - centre) @ rot.T + centre + shift
        out[..., :2] = xy / np.array([width, height])
        out[..., 2] *= s
        return out

    pose, left, right = move(pose), move(left), move(right)
    for hand in (left, right):
        hand[..., :2] += rng.normal(0, aug["jitter"], size=hand[..., :2].shape).astype(np.float32)
    if aug.get("second_hand_p") and rng.random() < aug["second_hand_p"]:
        left, right = FF.second_hand_distractor(pose, left, right, rng)     # v2: a non-spelling hand in view (G5-like)
    if aug.get("hand_noise"):                     # v2: low-resolution extraction noise, in hand units (drawn per clip)
        sd = float(rng.uniform(0, aug["hand_noise"]))
        left, right = FF.hand_noise(left, sd, rng), FF.hand_noise(right, sd, rng)
    t = len(pose)
    for _ in range(int(rng.integers(0, aug["hand_drop_spans"] + 1))):
        n = int(rng.integers(1, aug["hand_drop_max_frames"] + 1))
        if t > n:
            k = int(rng.integers(0, t - n))
            left[k:k + n] = np.nan
            right[k:k + n] = np.nan
    return pose, left, right, float(rng.uniform(*aug["stretch"]))


CONTROLS = ("no_hand", "still", "shuffled", "reversed")
#: v2 controls (reports/fingerspelling_instrument_rule_v2.md section 2). ``constant``: no hand and no pose (G3a').
#: ``distractor`` / ``distractor_raised``: a still second hand in the empty slot, at or above the spelling hand (G3e).
#: Never trained on (G3f, G3g): ``rest_hand``, a present but resting spelling hand (the clip's mean shape, held low and
#: still); ``frozen_shape``, the clip's real wrist path with the hand shape frozen to its median (motion, no letters).
CONTROLS_V2 = ("constant", "distractor", "distractor_raised", "rest_hand", "frozen_shape")


def _spelling_slot(left, right):
    return "left" if FF.present(left).sum() > FF.present(right).sum() else "right"


def apply_control(name: str, pose, left, right, rng):
    """Validation controls on landmarks (before features):

    - ``no_hand``: both hand slots removed on every frame (the arm still moves);
    - ``still``: every frame replaced by the clip's middle frame that holds a hand (a held handshape, no movement);
    - ``shuffled``: frames in a random order;
    - ``reversed``: frames in reverse order (report only: it spells the reversed string)."""
    pose, left, right = np.array(pose), np.array(left), np.array(right)
    t = len(pose)
    if name == "no_hand":
        left[:] = np.nan
        right[:] = np.nan
    elif name == "still":
        has = np.flatnonzero(FF.present(left) | FF.present(right))
        k = int(has[len(has) // 2]) if len(has) else t // 2
        pose, left, right = pose[[k] * t], left[[k] * t], right[[k] * t]
    elif name == "shuffled":
        order = rng.permutation(t)
        pose, left, right = pose[order], left[order], right[order]
    elif name == "reversed":
        pose, left, right = pose[::-1], left[::-1], right[::-1]
    elif name == "constant":
        left[:] = np.nan
        right[:] = np.nan
        pose[:] = np.nan
    elif name in ("distractor", "distractor_raised"):
        slot = _spelling_slot(left, right)             # decided BEFORE the distractor (after it, presence ties)
        left, right = FF.second_hand_distractor(pose, left, right, rng)
        if name == "distractor_raised":
            spell, other = (left, right) if slot == "left" else (right, left)
            # the still hand held clearly above the spelling hand: v1's height tie-break would take it
            lift = np.nanmedian(other[:, 0, 1]) - np.nanmedian(spell[:, 0, 1]) + 0.15
            other[..., 1] -= lift
    elif name in ("rest_hand", "frozen_shape"):
        slot = _spelling_slot(left, right)
        hand = left if slot == "left" else right
        has = FF.present(hand)
        if has.any():
            local = hand[has] - hand[has][:, :1]
            if name == "frozen_shape":
                shape = np.median(local, axis=0)
                new = hand[:, :1] + shape[None]                    # the real wrist path, one handshape
            else:
                # an AUTHORED relaxed rest hand (not the clip's own shapes): fingers hanging down, loosely curled
                # authored with 21 joints, then cut to the route's joints (Route B hands carry joints 0-6 only)
                j = hand.shape[1]
                if j > 17:
                    size = float(np.median(np.linalg.norm(local[:, 9, :2], axis=1)))
                    mirrored = bool(np.median(local[:, 5, 0] - local[:, 17, 0]) < 0)
                else:                       # wrist -> index MCP is 0.975 x wrist -> middle MCP in the authored hand
                    size = float(np.median(np.linalg.norm(local[:, 5, :2], axis=1))) / 0.975
                    mirrored = bool(np.median(local[:, 4, 0] - local[:, 5, 0]) < 0)
                shape = FF.relaxed_rest_hand(size, mirrored=mirrored)[:j]
                low = np.nanmax(hand[has][:, 0, 1])                 # the lowest wrist position of the clip
                wrist = np.array([np.nanmedian(hand[has][:, 0, 0]), low + 0.05, 0.], dtype=np.float32)
                new = np.repeat((wrist + shape)[None], t, axis=0)
                new[..., :2] += np.cumsum(rng.normal(0, 0.001, size=(t, 1, 2)), axis=0)
            new[~has] = np.nan
            hand = new.astype(np.float32)
        other = np.full_like(hand, np.nan)
        left, right = (hand, other) if slot == "left" else (other, hand)
    else:
        raise ValueError(f"unknown control {name!r}")
    return pose, left, right


# ---- batching -------------------------------------------------------------------------------------------------------

def make_batches(lengths, frames_per_batch: int, rng, shuffle: bool = True) -> list[list[int]]:
    """Index batches of similar lengths whose padded size (longest x count) stays within ``frames_per_batch``."""
    lengths = np.asarray(lengths)
    noise = rng.uniform(0, 0.1, size=len(lengths)) if shuffle else np.zeros(len(lengths))
    order = np.argsort(lengths * (1 + noise), kind="stable")
    batches, cur, longest = [], [], 0
    for i in order:
        n = int(lengths[i])
        if cur and max(longest, n) * (len(cur) + 1) > frames_per_batch:
            batches.append(cur)
            cur, longest = [], 0
        cur.append(int(i))
        longest = max(longest, n)
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


class ClipDataset:
    """torch-style dataset over corpus entries (features computed on the fly, augmented when ``aug`` is given)."""

    def __init__(self, corpus: Corpus, entries, use_z: bool, aug: dict | None, seed: int):
        self.corpus, self.entries, self.use_z, self.aug, self.seed = corpus, entries, use_z, aug, seed
        self.epoch = 0

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, k):
        rng = np.random.default_rng((self.seed, self.epoch, k)) if self.aug is not None else None
        e = self.entries[k]
        v2 = self.corpus.version == "v2"
        if rng is not None and rng.random() < self.aug.get("no_hand_negative_p", 0.):
            # v2 (G3a): the clip with both hands removed must read as nothing (an empty CTC target: all blank)
            x = self.corpus.features(e, use_z=self.use_z, control="no_hand", rng=rng)
            return (x, [], CHECK_OK) if v2 else (x, [])
        x = self.corpus.features(e, use_z=self.use_z, rng=rng, aug=self.aug)
        if not v2:
            return x, e.ids
        # v2 post-augmentation positive check: a labelled example must still show the spelling hand; otherwise the
        # clean example is used, and if even that fails the label is dropped (never a label on a hand-free input)
        if positive_ok(x, e.ids, self.corpus):
            return x, e.ids, CHECK_OK
        x = self.corpus.features(e, use_z=self.use_z)
        if positive_ok(x, e.ids, self.corpus):
            return x, e.ids, CHECK_REVERTED
        return self.corpus.features(e, use_z=self.use_z, control="no_hand"), [], CHECK_LABEL_DROPPED


#: v2's post-augmentation positive check (rule section 4). A labelled example must hold the spelling hand on at least
#: the training presence floor (``data.min_present_share``, 0.25: the clip filter's own floor) of its frames AND on at
#: least ``ctc_min_frames(target)`` frames: CTC needs one frame per emitted token plus one blank between equal
#: neighbours, and a letter cannot be read off a frame without the hand.
CHECK_OK, CHECK_REVERTED, CHECK_LABEL_DROPPED = 0, 1, 2


def positive_ok(x: np.ndarray, ids, corpus) -> bool:
    if not ids:
        return True
    sl = FF.feature_slices_v2(corpus.joints) if corpus.version == "v2" else FF.feature_slices(False)
    present = x[:, sl["present"]][:, 0] > 0
    return (len(x) >= ctc_min(ids) and present.sum() >= ctc_min(ids)
            and present.mean() >= corpus.min_present_share)


def collate(items):
    """(features, lengths, targets) for 2-tuples; v2 items carry a third element (the positive-check outcome) and the
    batch then also returns its counts (reverted, label dropped)."""
    import torch
    lengths = [len(it[0]) for it in items]
    t = max(lengths)
    out = np.zeros((len(items), t, items[0][0].shape[1]), dtype=np.float32)
    for b, it in enumerate(items):
        out[b, :len(it[0])] = it[0]
    batch = (torch.from_numpy(out), torch.tensor(lengths), [it[1] for it in items])
    if len(items[0]) > 2:
        flags = [it[2] for it in items]
        batch += (dict(reverted=flags.count(CHECK_REVERTED), label_dropped=flags.count(CHECK_LABEL_DROPPED)),)
    return batch


def loader(dataset, batches, workers: int):
    import torch
    return torch.utils.data.DataLoader(dataset, batch_sampler=batches, collate_fn=collate, num_workers=workers,
                                       persistent_workers=False, pin_memory=False)


# ---- model use --------------------------------------------------------------------------------------------------------

def build_model(model_cfg: dict, use_z: bool, max_frames: int, input_dim: int | None = None):
    from signtranslator.models import fingerspelling_ctc as M
    cfg = M.CTCConfig(input_dim=input_dim or FF.feature_dim(use_z), max_frames=max_frames, **model_cfg)
    return M.FingerspellingCTC(cfg)


def fit_normaliser(corpus: Corpus, entries, use_z: bool, limit: int, seed: int):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(entries), size=min(limit, len(entries)), replace=False)
    xs = np.concatenate([corpus.features(entries[i], use_z=use_z) for i in pick])
    return xs.mean(0), xs.std(0)


def read(model, corpus: Corpus, entries, use_z: bool, device: str, control: str | None = None, stretch=None,
         frames_per_batch: int = 32768, seed: int = 0) -> list[str]:
    """Greedy readings of the entries, in order. ``stretch``: None, a number, or a per-entry list."""
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    model.eval()
    out = [None] * len(entries)
    rng = np.random.default_rng(seed)
    feats = []
    for k, e in enumerate(entries):
        s = stretch[k] if isinstance(stretch, (list, tuple, np.ndarray)) else (stretch or 1.0)
        x = corpus.features(e, use_z=use_z, control=control, stretch=float(s),
                            rng=np.random.default_rng((seed, k)) if control else None)
        feats.append(x[:model.config.max_frames])
    batches = make_batches([len(x) for x in feats], frames_per_batch, rng, shuffle=False)
    with torch.no_grad():
        for b in batches:
            x, lengths, _ = collate([(feats[i], []) for i in b])
            lp = model(x.to(device), lengths.to(device))
            for i, ids in zip(b, M.greedy_decode(lp, lengths)):
                out[i] = M.decode(ids)
    return out


# ---- statistics -----------------------------------------------------------------------------------------------------

def cluster_bootstrap(clusters, refs, hyps, reps: int = 2000, seed: int = 0) -> dict:
    """Corpus CER and a 95% percentile interval resampling *clusters* (signers, spans...) with replacement."""
    from signtranslator.models.fingerspelling_ctc import edit_distance
    by = {}
    for c, r, h in zip(clusters, refs, hyps):
        d = by.setdefault(c, [0, 0])
        d[0] += edit_distance(r, h)
        d[1] += len(r)
    keys = sorted(by)
    errs = np.array([by[s][0] for s in keys], dtype=float)
    lens = np.array([by[s][1] for s in keys], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(reps, len(keys)))
    boot = errs[draws].sum(1) / np.maximum(lens[draws].sum(1), 1)
    return dict(cer=float(errs.sum() / lens.sum()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                clusters=len(keys), clips=len(refs), characters=int(lens.sum()))


def signer_bootstrap(entries, refs, hyps, reps: int = 2000, seed: int = 0) -> dict:
    """:func:`cluster_bootstrap` over the entries' signers."""
    out = cluster_bootstrap([e.signer for e in entries], refs, hyps, reps, seed)
    out["signers"] = out["clusters"]
    return out


def chance_cer(refs, hyps, seed: int = 0) -> float:
    """CER of each reading against another clip's reference (a fixed derangement): the 'unrelated reading' level."""
    from signtranslator.models.fingerspelling_ctc import cer
    n = len(refs)
    if n < 2:
        raise ValueError("chance needs two clips")
    perm = np.random.default_rng(seed).permutation(n)
    pos = np.empty(n, dtype=int)
    pos[perm] = np.arange(n)
    shifted = [refs[perm[(pos[i] + 1) % n]] for i in range(n)]       # never the clip's own reference
    return cer(shifted, hyps)


def letters_only(text: str) -> str:
    from signtranslator.models.fingerspelling_ctc import LETTERS
    return "".join(c for c in text if c in LETTERS)


def signed_characters(text: str) -> int:
    """Characters a signer spells (every character but spaces): the numerator of the spelling rate."""
    return sum(1 for c in text if not c.isspace())


def slow_plan(entries, present_frames, target: float = TARGET_RATE, min_stretch: float = MIN_SLOW_STRETCH,
              max_frames: int = 768) -> list[tuple[int, float]]:
    """G4's clips: (index, stretch) for every entry whose spelling rate (signed characters over hand-present time)
    exceeds ``target`` by at least ``min_stretch`` and still fits ``max_frames`` once slowed to ``target``."""
    out = []
    for k, (e, present) in enumerate(zip(entries, present_frames)):
        if present <= 0:
            continue
        rate = signed_characters(e.prompt) / (present / FF.TARGET_FPS)
        stretch = rate / target
        if stretch >= min_stretch and e.frames * stretch <= max_frames:
            out.append((k, float(stretch)))
    return out


TOKEN = re.compile(r"[a-z]+")


def token_errors(ref: str, hyp: str) -> list[tuple[str, int, int]]:
    """(token, errors, length) for each alphabetic token of ``ref``: substitutions and deletions of its characters, and
    insertions between or right after them (an insertion before a token's first character counts for the previous
    character's token, if any)."""
    from signtranslator.models.fingerspelling_ctc import align
    owner = [-1] * len(ref)
    tokens = []
    for t, m in enumerate(TOKEN.finditer(ref)):
        tokens.append([m.group(), 0, len(m.group())])
        for i in range(m.start(), m.end()):
            owner[i] = t
    i = 0
    for op, _, _ in align(ref, hyp):
        if op == "ins":
            t = owner[i - 1] if i > 0 else -1
        else:
            t = owner[i]
            i += 1
        if op != "match" and t >= 0:
            tokens[t][1] += 1
    return [tuple(x) for x in tokens]


def seen_unseen(refs, hyps, train_tokens: set) -> dict:
    """Letters-only CER on tokens seen in FSboard train prompts against tokens never seen there (a spelling-prior
    leakage check: a reader that guesses familiar words does better on the seen ones)."""
    acc = dict(seen=[0, 0, 0], unseen=[0, 0, 0])
    for r, h in zip(refs, hyps):
        for tok, err, n in token_errors(r, h):
            a = acc["seen" if tok in train_tokens else "unseen"]
            a[0] += err
            a[1] += n
            a[2] += 1
    out = {k: dict(cer=(v[0] / v[1]) if v[1] else None, letters=v[1], tokens=v[2]) for k, v in acc.items()}
    s, u = out["seen"]["cer"], out["unseen"]["cer"]
    out["unseen_minus_seen"] = (u - s) if s is not None and u is not None else None
    return out


def near_miss_report(per_letter: dict, sets=NEAR_MISS_SETS) -> dict:
    """For each near-miss set: how often each member was read as another member (from :func:`per_char` output)."""
    out = {}
    for group in sets:
        rows = {}
        for c in group:
            v = per_letter.get(c) or {}
            subs = v.get("substituted_as", {})
            rows[c] = dict(count=v.get("count", 0), as_other_member={o: subs.get(o, 0) for o in group if o != c})
        out[group] = rows
    return out


# ---- train --------------------------------------------------------------------------------------------------------------

def load_cache(store, studies, splits=("train",), allow_partial: bool = False, root: str | None = None):
    """(payloads, manifest): every cache file of the studies' ``splits`` (each set complete unless ``allow_partial``),
    with SHA-256s. Only the listed splits are fetched."""
    keys = []
    for study in studies:
        for split in splits:
            keys += [k for k in store.list(cache_prefix(study, split, root)) if k.endswith(".npz")]
    names = [k.rsplit("/", 1)[-1][:-len(".npz")] for k in keys]
    sets = complete_sets(names) if names else {}
    if not allow_partial and not sets_complete(sets, studies, splits):
        raise SystemExit(f"ALERT the cache is incomplete for {list(splits)}: {json.dumps(sets)}")
    payloads, manifest = [], []
    for k in sorted(keys):
        b = store.get(k)
        payloads.append(b)
        manifest.append(dict(key=k, sha256=hashlib.sha256(b).hexdigest(), bytes=len(b)))
    return payloads, dict(cache=manifest, sets=sets)


def held_out_signer_keys(store, studies) -> set:
    """Signer keys of the test cache files, from their JSON index only (no landmark is decompressed)."""
    keys = set()
    for study in studies:
        for k in store.list(cache_prefix(study, "test")):
            if k.endswith(".npz"):
                keys |= {FSB.record_key(r) for r in FSB.read_index(store.get(k))["clips"]}
    return keys


def training_phrase_keys(corpus: Corpus, train) -> list[str]:
    """The phrase keys that count as "seen in training": for v2, the corpus's train-split CANDIDATES before the clip
    filters (the same set that decided dev/test), not only the clips that pass them; v1: the train entries."""
    if corpus.version == "v2":
        return sorted(corpus.train_phrase_keys)
    return sorted({FSB.phrase_key(e.prompt) for e in train})


def train_tokens(corpus: Corpus, entries) -> list[str]:
    return sorted({t for e in entries for t in TOKEN.findall(e.prompt)})


def cmd_train(args) -> int:
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    cfg = load_config(args.config)
    d, tr, aug = cfg["data"], cfg["train"], cfg["augment"]
    use_z = bool(d["use_z"])
    store = r2_store() if not args.local_cache else None
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if d.get("features") == "v2" and not getattr(args, "prefix", None):
        raise SystemExit("ALERT a v2 config: train it with scripts/fingerspelling_l1_v2.py (its rule, prefix and checks)")
    if d.get("route") in ("A", "B") and not d.get("heldout_persons"):
        raise SystemExit("ALERT v2 needs heldout_persons (FSboard validation/test persons): the retired test index is "
                         "never read")
    run_prefix = f"{getattr(args, 'prefix', None) or RUN_PREFIX}/runs/{args.run}"
    if store is not None and store.list(run_prefix + "/"):
        raise SystemExit(f"ALERT {run_prefix} already holds objects: a run name is used once")
    t0 = time.time()
    if args.local_cache:
        files = sorted(Path(args.local_cache).glob("*.npz"))
        if any(FSB.parse_shard_name(f.name[:-len(".npz")])["split"] != "train" for f in files):
            raise SystemExit("ALERT training reads train cache files only")
        payloads = [f.read_bytes() for f in files]
        manifest = dict(cache=[dict(key=f.name, sha256=hashlib.sha256(b).hexdigest(), bytes=len(b))
                               for f, b in zip(files, payloads)], sets={})
        held_out = set()
    else:
        payloads, manifest = load_cache(store, d["studies"], ("train",), args.allow_partial, d.get("cache_root"))
        if d.get("heldout_persons"):
            # v2 Route A: FSboard validation and test persons (``fsboard:<id>``, from FSboard's metadata JSON)
            held_out = set(json.loads(Path(d["heldout_persons"]).read_text()))
        else:
            held_out = held_out_signer_keys(store, d["studies"])
    log(f"cache: {len(payloads)} train shards loaded in {time.time() - t0:.0f} s")
    corpus = Corpus(payloads, {"train", "dev"}, d, stretch_max=aug["stretch"][1],
                    stretch_min=1.0 if d.get("features") == "v2" else aug["stretch"][0])
    del payloads
    train = [e for e in corpus.entries if e.split == "train"]
    dev = [e for e in corpus.entries if e.split == "dev"]
    signer_sets = FSB.check_signer_disjoint(
        [dict(signer_key=e.signer, split="train", split_used=e.split) for e in corpus.entries]
        + [dict(signer_key=k, split="test", split_used="test") for k in held_out])
    if not signer_sets["disjoint"]:
        raise SystemExit("ALERT train, dev and test signers are not disjoint")
    manifest.update(config=cfg, config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                    clips=dict(train=len(train), dev=len(dev)), signers=signer_sets["signers"], dropped=corpus.dropped,
                    git=git_commit(), torch=torch.__version__, run=args.run, data_attribution=FSB.ATTRIBUTION,
                    test_signers_checked_from_index=len(held_out), **(getattr(args, "extra_manifest", None) or {}))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    (out / "train_tokens.json").write_text(json.dumps(train_tokens(corpus, train)))
    # v2's phrase identity: the corpus's own train-split candidate keys (before the clip filters), the same set that
    # decided which dev/test sequences are phrase-unseen
    keys = training_phrase_keys(corpus, train)
    (out / "train_prompt_hashes.json").write_text(json.dumps(keys))
    log(f"clips train {len(train)} dev {len(dev)}; signers {json.dumps(signer_sets['signers'])}; dropped {json.dumps(corpus.dropped)}")
    if store is not None:
        put_or_fail(store, f"{run_prefix}/manifest.json", (out / "manifest.json").read_bytes())
        put_or_fail(store, f"{run_prefix}/train_tokens.json", (out / "train_tokens.json").read_bytes())
        put_or_fail(store, f"{run_prefix}/train_prompt_hashes.json", (out / "train_prompt_hashes.json").read_bytes())

    torch.manual_seed(tr["seed"])
    device = args.device
    model = build_model(cfg["model"], use_z, d["max_frames"], corpus.input_dim(use_z)).to(device)
    mean, std = fit_normaliser(corpus, train, use_z, 3000, tr["seed"])
    model.set_normaliser(mean, std)
    log(f"model parameters {M.parameter_count(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"], betas=(0.9, 0.98))
    rng = np.random.default_rng(tr["seed"])
    data = ClipDataset(corpus, train, use_z, aug, tr["seed"])
    lengths = [min(d["max_frames"], int(e.frames * aug["stretch"][1]) + 1) for e in train]
    per_epoch = len(make_batches(lengths, tr["frames_per_batch"], np.random.default_rng(0)))
    total = per_epoch * tr["epochs"]
    budget = tr["budget_hours"] * 3600
    started = time.time()
    step, best, history, infeasible, last_lr = 0, None, [], 0, None
    checks = {}
    amp = device.startswith("cuda")
    for epoch in range(tr["epochs"]):
        data.epoch = epoch
        batches = make_batches(lengths, tr["frames_per_batch"], rng)
        model.train()
        frames = 0
        for batch in loader(data, batches, tr["workers"]):
            x, lens, ids = batch[0], batch[1], batch[2]
            if len(batch) > 3:
                for key, n in batch[3].items():
                    checks[key] = checks.get(key, 0) + int(n)
            progress = max(step / max(1, total), (time.time() - started) / budget)
            last_lr = M.lr_at(step, progress, tr["warmup_steps"], tr["lr"])
            for g in opt.param_groups:
                g["lr"] = last_lr
            infeasible += M.ctc_infeasible(lens.tolist(), ids)
            x, lens = x.to(device, non_blocking=True), lens.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lp = model(x, lens)
            loss = M.ctc_loss(lp, lens, ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            step += 1
            frames += int(lens.sum())
            if step % 200 == 0:
                history.append(dict(step=step, epoch=epoch, loss=float(loss.detach()), lr=opt.param_groups[0]["lr"]))
            if time.time() - started > budget:
                break
        spent = time.time() - started
        log(f"epoch {epoch + 1}/{tr['epochs']} steps {step} elapsed {spent:.0f} s frames/s "
            f"{frames / max(1e-9, spent / (epoch + 1)):.0f} ctc-impossible items so far {infeasible}")
        last = time.time() - started > budget or epoch + 1 == tr["epochs"]
        if (epoch + 1) % tr["eval_every_epochs"] == 0 or last:
            hyps = read(model, corpus, dev, use_z, device)
            refs = [e.prompt for e in dev]
            dev_cer = M.cer(refs, hyps)
            history.append(dict(step=step, epoch=epoch, dev_cer=dev_cer, elapsed=spent, ctc_impossible=infeasible))
            ckpt = dict(model=model.state_dict(), config=model.config.to_dict(), use_z=use_z, epoch=epoch, step=step,
                        dev_cer=dev_cer, run=args.run, data_attribution=FSB.ATTRIBUTION,
                        manifest_sha256=hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())
            buf = io.BytesIO()
            torch.save(ckpt, buf)
            (out / f"epoch-{epoch + 1:03d}.pt").write_bytes(buf.getvalue())
            if store is not None:
                put_or_fail(store, f"{run_prefix}/checkpoints/epoch-{epoch + 1:03d}.pt", buf.getvalue())
            if best is None or dev_cer < best[0]:
                best = (dev_cer, epoch + 1)
            log(f"eval epoch {epoch + 1}: checkpoint stored")
        if last:
            break
    (out / "metrics.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    summary = dict(run=args.run, positive_check=checks, best_epoch=best[1] if best else None, steps=step, elapsed=time.time() - started,
                   ctc_impossible_items=infeasible, final_lr=last_lr, peak_lr=tr["lr"], data_attribution=FSB.ATTRIBUTION)
    (out / "best.json").write_text(json.dumps(summary, indent=1))
    if store is not None:
        put_or_fail(store, f"{run_prefix}/metrics.jsonl", (out / "metrics.jsonl").read_bytes())
        put_or_fail(store, f"{run_prefix}/best.json", (out / "best.json").read_bytes())
    log(f"train done: {step} steps, best checkpoint epoch {summary['best_epoch']}, ctc-impossible items {infeasible}")
    return 0


def git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---- smoke -------------------------------------------------------------------------------------------------------------

def cmd_smoke(args) -> int:
    """A tiny model on a few train-split clips: loss must fall, decoding and every control must run. Never reads test."""
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    cfg = load_config(args.config)
    sm, d = cfg["smoke"], cfg["data"]
    use_z = bool(d["use_z"])
    if args.local_shards:
        payloads = []
        for p in args.local_shards:
            name = Path(p).name
            if FSB.parse_shard_name(name)["split"] != "train":
                raise SystemExit("ALERT the smoke reads train shards only")
            clips = list(FSB.iter_shard(p, limit=args.limit))
            payloads.append(FSB.pack_clips(clips, name, "local"))
    else:
        store = r2_store()
        if any("/train/" not in k for k in args.cache_keys):
            raise SystemExit("ALERT the smoke reads train shards only")
        payloads = [store.get(k) for k in args.cache_keys]
    corpus = Corpus(payloads, {"train", "dev"}, d, stretch_max=cfg["augment"]["stretch"][1])
    entries = corpus.entries[:sm["clips"]]
    if len(entries) < 4:
        raise SystemExit("ALERT too few usable clips for the smoke")
    torch.manual_seed(0)
    model = build_model(sm["model"], use_z, d["max_frames"], corpus.input_dim(use_z)).to(args.device)
    mean, std = fit_normaliser(corpus, entries, use_z, len(entries), 0)
    model.set_normaliser(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=sm["lr"])
    data = ClipDataset(corpus, entries, use_z, None, 0)
    items = [data[k] for k in range(len(data))]
    losses = []
    for step in range(sm["steps"]):
        model.train()
        x, lens, ids = collate(items)[:3]
        loss = M.ctc_loss(model(x.to(args.device), lens.to(args.device)), lens.to(args.device), ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    fell = losses[-1] < (1 - sm["min_loss_drop"]) * losses[0]
    hyps = read(model, corpus, entries, use_z, args.device)
    controls = {c: read(model, corpus, entries[:4], use_z, args.device, control=c) for c in CONTROLS}
    stretched = read(model, corpus, entries[:4], use_z, args.device, stretch=[1.5] * 4)
    ok = fell and len(hyps) == len(entries) and all(len(v) == 4 for v in controls.values()) and len(stretched) == 4
    log(f"smoke: {len(entries)} clips, {sm['steps']} steps, loss fell by the declared share: {'yes' if fell else 'no'}; "
        f"readings {len(hyps)}; controls run {len(controls)}; dropped {json.dumps(corpus.dropped)}")
    log("SMOKE ok" if ok else "SMOKE failed")
    return 0 if ok else 2


# ---- validate (declared rule only) -------------------------------------------------------------------------------------

def declared_rule_sha(path: Path | None = None) -> str:
    path = path or RULE_FILE
    text = path.read_text()
    if "Status: DECLARED" not in text:
        raise SystemExit("ALERT the instrument rule is not declared (still a draft): no test signer is read")
    return hashlib.sha256(path.read_bytes()).hexdigest()


# The thresholds of reports/fingerspelling_instrument_rule.md section 3 (DRAFT). G6 (renders) and the anti-favourability
# controls belong to the read; G7 is the test suite.
GATES = dict(g1_letters_hi=0.25, g2_min_count=50, g2_min_recall=0.80, g2_min_precision=0.80, g2_min_graded=20,
             g3a_max_letters=0.5, g3a_min_cer=0.95, g3b_min_cer=0.85, g3c_min_cer=0.80, g3c_chance_margin=0.10,
             g4_max_rise=0.10, g4_min_clips=100, g5_min_letters=MIN_G5_LETTERS, g5_margin=0.15)


def gates(result: dict, g: dict = GATES) -> dict:
    """Pass/fail of G1-G5 from a validation result (section 3 of the rule). ``g1_to_g5_passed`` needs every one; a
    missing G5 (cross-domain set not built or too small) fails it."""
    graded = sorted(c for c, v in result["per_letter"].items()
                    if v["count"] >= g["g2_min_count"] and (v["recall"] or 0.) >= g["g2_min_recall"]
                    and (v["precision"] or 0.) >= g["g2_min_precision"])
    c = result["controls"]
    slow = result["slow_rate"]
    g5 = result.get("cross_domain")
    out = dict(
        G1=result["letters_only"]["hi"] <= g["g1_letters_hi"],
        G2=len(graded) >= g["g2_min_graded"],
        G3a=c["no_hand"]["letters_per_clip"] <= g["g3a_max_letters"] and c["no_hand"]["cer"] >= g["g3a_min_cer"],
        G3b=c["still"]["cer"] >= g["g3b_min_cer"],
        G3c=c["shuffled"]["cer"] >= g["g3c_min_cer"] and c["shuffled"]["cer"] >= result["chance_cer"] - g["g3c_chance_margin"],
        G4=slow["clips"] >= g["g4_min_clips"] and slow["cer"] <= slow["cer_unstretched_same_clips"] + g["g4_max_rise"],
        G5=bool(g5) and g5["letters_only"]["characters"] >= g["g5_min_letters"]
        and g5["letters_only"]["hi"] <= result["letters_only"]["hi"] + g["g5_margin"])
    return dict(passed=out, g1_to_g5_passed=all(out.values()), graded_letters=graded)


def cmd_validate(args) -> int:
    """In-domain held-out-signer CER, per-letter reliability, controls, the slow-rate check, seen/unseen tokens on FSboard
    test signers, and the cross-domain set (G5), as the declared rule defines them. Writes validation.json (figures)
    and uploads it write-once."""
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    if declared_rule_sha() != args.declared_sha:
        raise SystemExit("ALERT the rule file's SHA-256 differs from --declared-sha")
    cfg = load_config(args.config)
    d = cfg["data"]
    store = r2_store()
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    best = json.loads(store.get(f"{run_prefix}/best.json"))
    ckpt = torch.load(io.BytesIO(store.get(f"{run_prefix}/checkpoints/epoch-{best['best_epoch']:03d}.pt")),
                      map_location=args.device, weights_only=False)
    from signtranslator.models.fingerspelling_ctc import CTCConfig, FingerspellingCTC
    model = FingerspellingCTC(CTCConfig(**ckpt["config"])).to(args.device)
    model.load_state_dict(ckpt["model"])
    use_z = bool(ckpt["use_z"])
    seen = set(json.loads(store.get(f"{run_prefix}/train_tokens.json")))
    payloads, manifest = load_cache(store, d["studies"], ("test",))
    corpus = Corpus(payloads, {"test"}, d)
    del payloads
    test = corpus.entries
    refs = [e.prompt for e in test]
    hyps = read(model, corpus, test, use_z, args.device)
    lo = [(letters_only(r), letters_only(h)) for r, h in zip(refs, hyps)]
    keep = [k for k, (r, _) in enumerate(lo) if r]
    result = dict(run=args.run, epoch=best["best_epoch"], rule_sha256=args.declared_sha, dropped=corpus.dropped,
                  data_attribution=FSB.ATTRIBUTION, in_domain=signer_bootstrap(test, refs, hyps),
                  chance_cer=chance_cer(refs, hyps),
                  letters_only=signer_bootstrap([test[k] for k in keep], [lo[k][0] for k in keep], [lo[k][1] for k in keep]),
                  per_letter=M.per_char(refs, hyps), seen_unseen=seen_unseen(refs, hyps, seen))
    result["near_miss"] = near_miss_report(result["per_letter"])
    result["controls"] = {}
    for c in CONTROLS:
        h = read(model, corpus, test, use_z, args.device, control=c)
        result["controls"][c] = dict(cer=M.cer(refs, h), letters_per_clip=float(np.mean([len(letters_only(x)) for x in h])))
    plan = slow_plan(test, [corpus.present_frames(e) for e in test], max_frames=model.config.max_frames)
    sel = [k for k, _ in plan]
    h = read(model, corpus, [test[k] for k in sel], use_z, args.device, stretch=[s for _, s in plan]) if sel else []
    result["slow_rate"] = dict(clips=len(sel), target_rate=TARGET_RATE, min_stretch=MIN_SLOW_STRETCH,
                               median_stretch=float(np.median([s for _, s in plan])) if plan else None,
                               cer=M.cer([refs[k] for k in sel], h) if sel else None,
                               cer_unstretched_same_clips=M.cer([refs[k] for k in sel], [hyps[k] for k in sel]) if sel else None)
    g5 = Corpus([store.get(G5_KEY)], {"g5"}, d, fixed_split="g5") if store.exists(G5_KEY) else None
    if g5 is not None and g5.entries:
        g5_refs = [letters_only(e.prompt) for e in g5.entries]
        g5_hyps = [letters_only(x) for x in read(model, g5, g5.entries, use_z, args.device)]
        result["cross_domain"] = dict(
            letters_only=cluster_bootstrap([f"{e.shard}:{e.clip}" for e in g5.entries], g5_refs, g5_hyps),
            by_signer=cluster_bootstrap([e.signer for e in g5.entries], g5_refs, g5_hyps),
            word_accuracy=float(np.mean([r == h for r, h in zip(g5_refs, g5_hyps)])) if g5_refs else None,
            dropped=g5.dropped)
    if result["slow_rate"]["cer"] is None:
        result["slow_rate"].update(cer=float("inf"), cer_unstretched_same_clips=0.)
    result["gates"] = gates(result)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    put_or_fail(store, f"{run_prefix}/validation/validation.json", (out / "validation.json").read_bytes())
    log(f"validate done: {len(test)} test clips read; validation.json stored")
    return 0


# ---- dry run ------------------------------------------------------------------------------------------------------------

def cmd_dry_run(args) -> int:
    """Decode local *train* shards: counts per split (train/dev), signer disjointness, canonicalisation decisions, the
    2D side check and 3D chirality, prompt repetition, feature shapes. No prompt text is written."""
    records, decisions, thumb, chir, hand_px = [], {}, [], [], []
    t0 = time.time()
    for p in args.shards:
        if FSB.parse_shard_name(Path(p).name)["split"] != "train":
            raise SystemExit("ALERT the dry run reads train shards only")
        for c in FSB.iter_shard(p, limit=args.limit):
            r = c.record()
            r["split_used"] = FSB.assign_split(c.split, r["signer_key"])
            times = c.timestamps / 1e6
            r["irregular_timestamps"] = FF.usable_times(times, c.frames, c.fps) is None or bool(
                np.ptp(np.diff(times)) > 0.5 / max(c.fps, 1.))
            records.append(r)
            x, info = FF.features(c.pose, c.left, c.right, c.width, c.height, c.fps, times=times)
            if not np.isfinite(x).all() or x.shape[1] != FF.FEATURE_DIM:
                raise SystemExit(f"ALERT bad features for clip {c.clip_id}")
            if info["present_share"] > 0:
                hand_px.append(info["hand_scale"])
            key = f"slot={info['slot']} mirrored={info['mirrored']}"
            decisions[key] = decisions.get(key, 0) + 1
            k = FF.canonical(c.pose, c.left, c.right, c.width, c.height, use_z=True)
            a, b = FF.thumb_midline_share(k["hand"]), FF.chirality(k["hand"])
            if a is not None and k["present"].sum() >= 10:
                thumb.append(a)
            if b is not None:
                chir.append(b)
    by_split = {}
    for r in records:
        by_split.setdefault(r["split_used"], []).append(r)
    from signtranslator.models.fingerspelling_ctc import encode
    prompts = {}
    for r in records:
        prompts.setdefault(r["prompt"].lower(), set()).add(r["signer_key"])
    summary = dict(shards=[Path(p).name for p in args.shards], seconds=round(time.time() - t0, 1),
                   splits={k: FSB.summarise(v) for k, v in sorted(by_split.items())},
                   disjoint=FSB.check_signer_disjoint(records), canonical_decisions=decisions,
                   feature_dim=FF.FEATURE_DIM, characters_outside_charset=sum(encode(r["prompt"])[1] for r in records),
                   prompts=dict(clips=len(records), unique=len(prompts),
                                spelled_by_more_than_one_signer=sum(len(v) > 1 for v in prompts.values())),
                   thumb_midline=dict(clips=len(thumb), median=float(np.median(thumb)) if thumb else None,
                                      at_least_0_8=int(np.sum(np.array(thumb) >= 0.8))),
                   chirality_3d=dict(clips=len(chir), median=float(np.median(chir)) if chir else None,
                                     right_handed_share_over_0_5=int(np.sum(np.array(chir) > 0.5))),
                   irregular_timestamps=sum(1 for r in records if r.get("irregular_timestamps")),
                   hand_pixels=dict(median=float(np.median(hand_px)) if hand_px else None,
                                    p10=float(np.percentile(hand_px, 10)) if hand_px else None,
                                    p90=float(np.percentile(hand_px, 90)) if hand_px else None,
                                    note="2D wrist to middle-finger MCP, pixels of the source video"))
    text = json.dumps(summary, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0


# ---- grading prerequisites (rule section 6, "Required before grading") ---------------------------------------------------

#: Each prerequisite is a stored result file under the run's folder and the condition it must meet. There is no waiver:
#: a missing file (for example the extractor check, which needs FSboard dev-signer videos) means L1 does not grade.
GRADE_REQUIREMENTS = {
    "g1_to_g5": ("validation/validation.json", lambda d: d.get("gates", {}).get("g1_to_g5_passed") is True),
    "g6_extractor_parity": ("prerequisites/g6.json", lambda d: d.get("passed") is True),
    "forearm180_read": ("prerequisites/forearm180-read.json",
                        lambda d: set(d.get("letters", {})) == set("abcdefghijklmnopqrstuvwxyz")),
    "degraded_read": ("prerequisites/degraded-read.json", lambda d: d.get("clips", 0) > 0),
    "extractor_check": ("prerequisites/extractor-check.json",
                        lambda d: d.get("clips", 0) >= 200 and (d.get("cer") or {}).get("within_0_05") is True),
    "asllvd_isolated_letters": ("prerequisites/asllvd-isolated.json", lambda d: d.get("clips", 0) > 0),
}


def grade_requirements(store, run: str) -> dict:
    """Per prerequisite: ``ok``, ``missing`` or ``failed``, with its key."""
    out = {}
    for name, (rel, check) in GRADE_REQUIREMENTS.items():
        key = f"{RUN_PREFIX}/runs/{run}/{rel}"
        if not store.exists(key):
            out[name] = dict(key=key, status="missing")
            continue
        try:
            ok = bool(check(json.loads(store.get(key))))
        except (ValueError, TypeError, AttributeError):
            ok = False
        out[name] = dict(key=key, status="ok" if ok else "failed")
    return out


def cmd_grade(args) -> int:
    """A stub: grading refuses unless every stored prerequisite holds; the declared read itself is not built yet."""
    req = grade_requirements(r2_store(), args.run)
    bad = {k: v["status"] for k, v in req.items() if v["status"] != "ok"}
    if bad:
        raise SystemExit(f"ALERT L1 may not grade: {json.dumps(bad, sort_keys=True)}")
    raise SystemExit("ALERT every prerequisite holds, but the declared read is not built yet: nothing graded")


def cmd_start(args) -> int:
    """The run's start marker, write-once, before any training step: commit, config SHA-256, time, smoke status."""
    store = r2_store()
    payload = json.dumps(dict(run=args.run, git=git_commit(), config=str(args.config),
                              config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                              started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), smoke="ok",
                              data_attribution=FSB.ATTRIBUTION), indent=1, sort_keys=True).encode()
    status = put_or_fail(store, f"{RUN_PREFIX}/started/{args.run}.json", payload)
    if status != "written":
        raise SystemExit(f"ALERT the start marker of {args.run} already exists: a run name is used once")
    log(f"start marker written for {args.run}")
    return 0


def cmd_upload_log(args) -> int:
    status = put_or_fail(r2_store(), args.key, Path(args.file).read_bytes())
    log(f"log {status}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("sources")
    c.add_argument("--studies", nargs="+", default=list(FSB.STUDIES))
    c.add_argument("--require-complete", action="store_true")
    c.set_defaults(func=cmd_sources)
    c = sub.add_parser("cache")
    c.add_argument("--studies", nargs="+", default=list(FSB.STUDIES))
    c.add_argument("--workers", type=int, default=6)
    c.add_argument("--allow-partial", action="store_true")
    c.set_defaults(func=cmd_cache)
    c = sub.add_parser("dry-run")
    c.add_argument("--shards", nargs="+", required=True)
    c.add_argument("--limit", type=int)
    c.add_argument("--out")
    c.set_defaults(func=cmd_dry_run)
    c = sub.add_parser("smoke")
    c.add_argument("--config", required=True)
    c.add_argument("--cache-keys", nargs="+", default=[])
    c.add_argument("--local-shards", nargs="+")
    c.add_argument("--limit", type=int, default=200)
    c.add_argument("--device", default="cpu")
    c.set_defaults(func=cmd_smoke)
    c = sub.add_parser("train")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--device", default="cuda")
    c.add_argument("--out-dir", default="/root/fingerspelling-l1/out")
    c.add_argument("--allow-partial", action="store_true")
    c.add_argument("--local-cache", help="a directory of train cache .npz files (tests; nothing is uploaded)")
    c.set_defaults(func=cmd_train)
    c = sub.add_parser("validate")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--declared-sha", required=True)
    c.add_argument("--device", default="cuda")
    c.add_argument("--out-dir", default="/root/fingerspelling-l1/validate")
    c.set_defaults(func=cmd_validate)
    c = sub.add_parser("grade")
    c.add_argument("--run", required=True)
    c.set_defaults(func=cmd_grade)
    c = sub.add_parser("start")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.set_defaults(func=cmd_start)
    c = sub.add_parser("upload-log")
    c.add_argument("--file", required=True)
    c.add_argument("--key", required=True)
    c.set_defaults(func=cmd_upload_log)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
