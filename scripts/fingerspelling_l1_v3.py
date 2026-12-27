"""Instrument L1 v3 (DRAFT until ``reports/fingerspelling_instrument_rule_v3.md`` is declared): a known-span letter
reader for isolated and slow fingerspelling. Split files, alignment, smoke, start, train, preflight, validate, gates.

    fingerspelling_l1_v3.py fetch-split --out-dir DIR                     v2's split files from R2, SHA-256 checked
    fingerspelling_l1_v3.py code-digest                                   SHA-256 over the declared code path
    fingerspelling_l1_v3.py smoke     --config C --split-dir DIR [--device cpu]
    fingerspelling_l1_v3.py start     --config C --run RUN --declared-sha SHA
    fingerspelling_l1_v3.py align     --config C --run RUN --declared-sha SHA --split-dir DIR [--device cuda]
    fingerspelling_l1_v3.py train     --config C --run RUN --declared-sha SHA --split-dir DIR [--device cuda]
    fingerspelling_l1_v3.py preflight --config C --run RUN --declared-sha SHA --split-dir DIR
    fingerspelling_l1_v3.py validate  --config C --run RUN --declared-sha SHA --split-dir DIR [--device cuda]

**Separate from v1 and v2.** v3's rule file (:data:`RULE_FILE`) and prefix (:data:`RUN_PREFIX`) are its own; v2's
command, rule and code stay frozen (v3 imports v2's module for the shared readers and gates and pins its bytes in the
v3 code digest). Every command but ``fetch-split``/``code-digest``/``smoke`` refuses unless the v3 rule is declared,
its SHA-256 equals ``--declared-sha`` and its ``Code digest`` line equals :func:`code_digest`.

**Data.** Positives: v2's Route A corpus (same split files, same persons, same features). Added in training:
- crops (1-6 letters of one word) and held letters, located by **forced alignment of the frozen v2 checkpoint**
  (:data:`V2_CHECKPOINT_SHA256`) on TRAINING clips only (``align``);
- ordinary-signing negatives (ASL Citizen train-side signers; How2Sign c02) and real-rest negatives (the first and
  last frames of ASL Citizen clips), all extracted with the positives' red/blue-swapped pipeline;
- a no-hand share.
Every negative and gate set is pinned shard by shard in :data:`SETS_FILE` (part of the code digest).

**Validate** reads once, under the declared rule, after :func:`preflight` (every metadata/SHA check BEFORE the
once-only marker), and applies :func:`gates_v3` mechanically.
"""
from __future__ import annotations

import argparse
import gzip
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

import fingerspelling_l1 as L1  # noqa: E402
import fingerspelling_l1_v2 as V2  # noqa: E402
from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fingerspelling_v3 as F3  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

RUN_PREFIX = "training-runs/fingerspelling-l1-v3"
RULE_FILE = ROOT / "reports" / "fingerspelling_instrument_rule_v3.md"
SETS_FILE = ROOT / "reports" / "fingerspelling_l1_v3_sets.json"
GX_SELECTION_FILE = ROOT / "reports" / "fingerspelling_l1_v3_gx_selection.json"
#: The frozen v2 checkpoint (run l1v2-a, its dev-best epoch 116): forced alignment only (training crops and held
#: letters; GI crops and the G3b' reference letter at validation). Never a reader of any gate.
V2_CHECKPOINT_KEY = "training-runs/fingerspelling-l1-v2/runs/l1v2-a/checkpoints/epoch-116.pt"
V2_CHECKPOINT_SHA256 = "516d83b39456fe7c9f21021847af7d58cd803ce57d9c7a9fc5d98acba069b777"
#: The declared code path.
CODE_FILES = ("scripts/fingerspelling_l1_v3.py", "scripts/fingerspelling_l1_v2.py", "scripts/fingerspelling_l1.py",
              "signtranslator/data_engineering/fingerspelling_v3.py",
              "signtranslator/data_engineering/fingerspelling_features.py",
              "signtranslator/data_engineering/fsboard.py", "signtranslator/models/fingerspelling_ctc.py",
              "scripts/fingerspelling_l1_v3_sets.py", "scripts/fingerspelling_landmarks_v3.py",
              "scripts/legacy_holistic_v3.py", "scripts/fingerspelling_landmarks.py", "scripts/legacy_holistic_arrays.py",
              "reports/fsboard_g0_signer_videos.json", "reports/fingerspelling_l1_v3_sets.json",
              "reports/fingerspelling_l1_v3_gx_selection.json", "configs/fingerspelling/l1_v3_draft.json",
              "configs/fingerspelling/l1_v2_draft.json")
LETTERS = "abcdefghijklmnopqrstuvwxyz"
#: The held frame is the aligned peak + 1 (clamped to the token's limit): on training clips the most letter-separable
#: frame is one frame after the CTC peak (nearest-centroid accuracy 0.755 at +1, 0.701 at 0, 0.717 at +2;
#: reports/fingerspelling_l1_v3_alignment_probe.json).
HOLD_OFFSET_FRAMES = 1
#: train refuses unless at least this share of training clips has a usable alignment (on training clips v2 reads 99%
#: within CER 0.2) and every kind of the mix has a non-empty pool: a kind never silently drops out.
MIN_ALIGNED_SHARE = 0.5


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


# ---- declaration, code pin --------------------------------------------------------------------------------------------

def code_digest(root: Path = ROOT, files=CODE_FILES) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode() + b"\0" + (Path(root) / f).read_bytes() + b"\0")
    return h.hexdigest()


def declared_rule(path: Path = RULE_FILE, declared_sha: str | None = None, root: Path = ROOT) -> str:
    """The v3 rule's SHA-256 if it is declared, equals ``declared_sha`` and pins this code; SystemExit otherwise."""
    path = Path(path)
    if not path.exists():
        raise SystemExit("ALERT the v3 rule file is missing: nothing is started, trained or read")
    text = path.read_text()
    if "Status: DECLARED" not in text:
        raise SystemExit("ALERT the v3 rule is not declared: nothing is started, trained or read")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if declared_sha is not None and sha != declared_sha:
        raise SystemExit("ALERT the v3 rule file's SHA-256 differs from --declared-sha")
    m = re.search(r"Code digest:\s*`?([0-9a-f]{64})`?", text)
    if not m or m.group(1) != code_digest(root):
        raise SystemExit("ALERT the v3 rule does not pin this code (Code digest mismatch)")
    return sha


def cmd_code_digest(args) -> int:
    print(code_digest())
    return 0


def cmd_fetch_split(args) -> int:
    return V2.cmd_fetch_split(args)


# ---- pinned sets -------------------------------------------------------------------------------------------------------

def sets_manifest(path: Path = SETS_FILE) -> dict:
    return json.loads(Path(path).read_text())


def load_set(store, name: str, manifest: dict | None = None) -> list[bytes]:
    """Every shard of a pinned set (``"<set>/<style>"``), each SHA-256 checked against :data:`SETS_FILE`."""
    manifest = manifest or sets_manifest()
    shards = manifest["sets"].get(name)
    if not shards:
        raise SystemExit(f"ALERT set {name} is not pinned")
    out = []
    for s in shards:
        b = store.get(s["key"])
        if hashlib.sha256(b).hexdigest() != s["sha256"]:
            raise SystemExit(f"ALERT {s['key']} differs from its pin")
        out.append(b)
    return out


def check_set_pins(store, manifest: dict | None = None, names=None) -> dict:
    """Metadata check of every pinned shard: present, SHA-256 equal (read, not decompressed), and the set's clip count
    equal to its pinned count. Returns {set: clips}."""
    manifest = manifest or sets_manifest()
    out = {}
    for name in (names or sorted(manifest["sets"])):
        clips = 0
        for b in load_set(store, name, manifest):
            clips += len(FSB.read_index(b)["clips"])
        want = manifest.get("clips", {}).get(name)
        if want is not None and clips != want:
            raise SystemExit(f"ALERT set {name}: {clips} items, pinned {want}")
        out[name] = clips
    return out


def kind_of(video_name: str) -> str:
    """``whole``, ``rest-start`` or ``rest-end`` from a negative item's name ``<stem>:<kind>:<style>``."""
    parts = str(video_name).split(":")
    if len(parts) < 3 or parts[-2] not in ("whole", "rest-start", "rest-end"):
        raise ValueError(f"not a v3 negative item name: {video_name!r}")
    return parts[-2]


def negdev_people(sets: dict, v3: dict) -> set:
    """The negative-dev ASL Citizen participants, from the pins file (rule: the ``n`` train-side participants with the
    lowest SHA-256(salt + participant), ``fingerspelling_l1_v3_sets.negdev_participants``); refuses fewer than the
    config's ``negatives.dev_signers``."""
    people = set((sets.get("negdev") or {}).get("participants") or ())
    if len(people) < int(v3["negatives"]["dev_signers"]):
        raise SystemExit(f"ALERT negative-dev has {len(people)} participants, the rule needs "
                         f"{v3['negatives']['dev_signers']}")
    return people


# ---- features of arbitrary landmark arrays (crops, holds) -------------------------------------------------------------

def features_of(corpus, rec: dict, pose, left, right, times, aug=None, rng=None, control=None, stretch: float = 1.0):
    """v2 features of given landmark arrays (as ``Corpus.features`` does for a stored clip)."""
    w, h, fps = rec["width"], rec["height"], rec["fps"]
    if aug is not None and rng is not None and rng.random() < aug.get("p", 1.0):
        pose, left, right, stretch = L1.augment(pose, left, right, w, h, aug, rng)
    if control is not None:
        pose, left, right = L1.apply_control(control, pose, left, right, rng or np.random.default_rng(0))
    x, _ = FF.features_v2(pose, left, right, w, h, fps, stretch=stretch, times=times, joints=corpus.joints,
                          lowpass_hz=corpus.lowpass_hz)
    return x


def token_text(e) -> str:
    """The entry's target as text, one character per token id (a prompt character outside the charset is dropped from
    the ids, so indices into ``e.prompt`` would not match the alignment's token indices)."""
    from signtranslator.models.fingerspelling_ctc import decode
    return decode(e.ids)


def letter_tokens(e) -> list[int]:
    """Token indices (into ``e.ids`` and the alignment's spans) of the letters a-z."""
    return [k for k, ch in enumerate(token_text(e)) if ch in LETTERS]


def clip_landmarks(corpus, e):
    rec, pose, left, right, times = corpus.landmarks(e)
    return rec, np.asarray(pose, dtype=np.float32), np.asarray(left, dtype=np.float32), \
        np.asarray(right, dtype=np.float32), times


def spelling_missing_rate(left, right) -> float:
    hand = left if FF.dominant_slot_v2(left, right) == "left" else right
    return float(1 - FF.present(hand).mean()) if len(hand) else 1.0


def crop_item(corpus, e, spans, i: int, j: int, m_left: int, m_right: int):
    """Landmarks of tokens i..j of entry ``e`` with natural margins (frames at TARGET_FPS -> seconds)."""
    rec, pose, left, right, times = clip_landmarks(corpus, e)
    a, b = F3.crop_window(spans, i, j, m_left, m_right)
    got = F3.crop_landmarks(pose, left, right, times, rec["fps"], a / FF.TARGET_FPS, b / FF.TARGET_FPS)
    return rec, got


def hold_frame(span: dict) -> int:
    return min(span["peak"] + HOLD_OFFSET_FRAMES, span["hi"])


def spelling_present(left, right) -> np.ndarray:
    hand = left if FF.dominant_slot_v2(left, right) == "left" else right
    return FF.present(hand)


#: A hold is dropped when the nearest visible-hand frame is more than this many frames (at TARGET_FPS) from the
#: aligned peak + HOLD_OFFSET_FRAMES (alignment probe: letter separability 0.755 at +1, 0.717 at +2, 0.588 at +3).
HOLD_MAX_DISTANCE_FRAMES = 1


def held_choice(rec, pose, left, right, times, span: dict) -> tuple[int | None, str]:
    """(raw frame to hold, outcome): the frame with the spelling hand present nearest the aligned peak +
    HOLD_OFFSET_FRAMES, inside the token's neighbour-safe limits (the swapped style misses the hand on about half the
    frames; a missing hand is never held under a letter label). Outcome ``"offset<k>"`` (k = -1, 0, 1 frames) when
    kept; ``"no_hand"`` when the hand is absent throughout the limits; ``"too_far"`` when the nearest visible frame is
    more than HOLD_MAX_DISTANCE_FRAMES away (frame -> None)."""
    c = F3.clock(times, len(pose), rec["fps"])
    target = hold_frame(span) / FF.TARGET_FPS
    p = F3.present_frame_near(spelling_present(left, right), c, target, span["lo"] / FF.TARGET_FPS,
                              span["hi"] / FF.TARGET_FPS)
    if p is None:
        return None, "no_hand"
    off = (float(c[p]) - target) * FF.TARGET_FPS
    if abs(off) > HOLD_MAX_DISTANCE_FRAMES + 1e-6:
        return None, "too_far"
    return p, f"offset{int(round(off)):+d}"


def held_index(rec, pose, left, right, times, span: dict) -> int | None:
    return held_choice(rec, pose, left, right, times, span)[0]


def hold_outcomes(corpus, entries, alignment: dict) -> dict:
    """Counts of :func:`held_choice` outcomes over every letter token of the aligned entries (report)."""
    out = {}
    for e in entries:
        a = alignment.get(f"{e.shard}:{e.clip}")
        if not a:
            continue
        rec, pose, left, right, times = clip_landmarks(corpus, e)
        for k in letter_tokens(e):
            _, why = held_choice(rec, pose, left, right, times, a["spans"][k])
            out[why] = out.get(why, 0) + 1
    kept = sum(v for k, v in out.items() if k.startswith("offset"))
    return dict(sorted(out.items()), kept=kept, letters=sum(v for k, v in out.items()),
                kept_share=kept / max(1, sum(out.values())))


def held_example(corpus, e, spans, rng, held_cfg: dict, margins: tuple):
    """(rec, landmarks or None, label ids): a held letter of a random letter token ``k``; the label is the token at
    the held frame, ``e.ids[k]``, whose limits contain that frame."""
    letters = letter_tokens(e)
    k = letters[int(rng.integers(len(letters)))]
    lo, hi = margins
    rec, got = held_item(corpus, e, spans, k, int(rng.integers(lo, hi + 1)), float(rng.uniform(*held_cfg["seconds"])),
                         float(rng.uniform(*held_cfg["noise_hand_units"])), rng)
    return rec, got, e.ids[k:k + 1]


def held_item(corpus, e, spans, k: int, m: int, hold_s: float, noise: float, rng):
    rec, pose, left, right, times = clip_landmarks(corpus, e)
    p = held_index(rec, pose, left, right, times, spans[k])
    if p is None:
        return rec, None
    t_hold = float(F3.clock(times, len(pose), rec["fps"])[p])
    a, b = F3.crop_window(spans, k, k, m, m)
    got = F3.held_letter(pose, left, right, times, rec["fps"], min(a / FF.TARGET_FPS, t_hold), t_hold,
                         max(b / FF.TARGET_FPS, t_hold), hold_s, rng, noise_sd=noise,
                         drop_p=spelling_missing_rate(left, right), hold_index=p)
    return rec, got


# ---- alignment --------------------------------------------------------------------------------------------------------

def load_v2_checkpoint(store, device: str):
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    b = store.get(V2_CHECKPOINT_KEY)
    if hashlib.sha256(b).hexdigest() != V2_CHECKPOINT_SHA256:
        raise SystemExit("ALERT the frozen v2 checkpoint differs from its pin")
    ck = torch.load(io.BytesIO(b), map_location=device, weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


def batched_log_probs(model, xs: dict, device: str = "cpu", frames_per_batch: int = 32768) -> dict:
    """Per-frame log-probabilities of inputs of at most the model's frames, several per forward pass."""
    import torch
    keys = sorted(xs, key=lambda k: len(xs[k]))
    out, batch, longest = {}, [], 0

    def flush(b):
        if not b:
            return
        t = max(len(xs[k]) for k in b)
        arr = np.zeros((len(b), t, xs[b[0]].shape[1]), dtype=np.float32)
        for i, k in enumerate(b):
            arr[i, :len(xs[k])] = xs[k]
        lengths = torch.tensor([len(xs[k]) for k in b], device=device)
        with torch.no_grad():
            lp = model(torch.from_numpy(arr).to(device), lengths).float().cpu().numpy()
        for i, k in enumerate(b):
            out[k] = lp[i, :len(xs[k])]
    for k in keys:
        n = len(xs[k])
        if batch and max(longest, n) * (len(batch) + 1) > frames_per_batch:
            flush(batch)
            batch, longest = [], 0
        batch.append(k)
        longest = max(longest, n)
    flush(batch)
    return out


def align_entries(model, corpus, entries, device: str, chunk: int = 2048) -> dict:
    """``"<shard>:<clip>" -> {spans, frames, reading_cer}`` for every entry the v2 model can align (forced alignment of
    the known prompt); entries with no path are counted under ``"unalignable"``."""
    from signtranslator.models.fingerspelling_ctc import edit_distance
    out, unalignable = {}, 0
    for c0 in range(0, len(entries), chunk):
        part = entries[c0:c0 + chunk]
        xs = {k: corpus.features(e)[:model.config.max_frames] for k, e in enumerate(part)}
        lps = batched_log_probs(model, {k: x for k, x in xs.items() if len(x)}, device)
        for k, e in enumerate(part):
            lp = lps.get(k)
            path = F3.forced_align(lp, e.ids) if lp is not None else None
            if path is None:
                unalignable += 1
                continue
            reading = V2.greedy_from_log_probs(lp)
            ref = e.prompt
            out[f"{e.shard}:{e.clip}"] = dict(spans=F3.token_spans(path, lp, e.ids), frames=len(lp),
                                              reading_cer=edit_distance(ref, reading) / max(1, len(ref)))
    return dict(entries=out, unalignable=unalignable)


def alignment_key(run: str) -> str:
    return f"{RUN_PREFIX}/alignment/{run}.json.gz"


def cache_digest(manifest: dict) -> str:
    """One SHA-256 over the positives' cache files (key and SHA of each, in order): binds an alignment to the cache."""
    return hashlib.sha256(json.dumps([(c["key"], c["sha256"]) for c in manifest["cache"]]).encode()).hexdigest()


def positives_corpus(store, d: dict, aug: dict):
    payloads, manifest = L1.load_cache(store, d["studies"], ("train",), False, d.get("cache_root"))
    corpus = L1.Corpus(payloads, {"train", "dev"}, d, stretch_max=aug["stretch"][1], stretch_min=1.0)
    return corpus, manifest


def cmd_align(args) -> int:
    sha = declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    d = V2.localise(cfg, Path(args.split_dir))
    store = L1.r2_store()
    key = alignment_key(args.run)
    if store.exists(key):
        raise SystemExit(f"ALERT {key} exists: an alignment is written once")
    corpus, manifest = positives_corpus(store, d, cfg["augment"])
    train = [e for e in corpus.entries if e.split == "train"]          # TRAINING clips only
    model = load_v2_checkpoint(store, args.device)
    t0 = time.time()
    res = align_entries(model, corpus, train, args.device)
    cap = float(cfg["v3"]["alignment"]["max_reading_cer"])
    usable = [e for e in train if (a := res["entries"].get(f"{e.shard}:{e.clip}")) and a["reading_cer"] <= cap]
    res["hold_outcomes"] = hold_outcomes(corpus, usable, res["entries"])
    log(f"hold outcomes over usable training letters: {json.dumps(res['hold_outcomes'])}")
    payload = dict(run=args.run, rule_sha256=sha, code_digest=code_digest(), v2_checkpoint_sha256=V2_CHECKPOINT_SHA256,
                   cache_digest=cache_digest(manifest), split="train", clips=len(train), **res,
                   written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    blob = gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0)
    if L1.put_or_fail(store, key, blob) != "written":
        raise SystemExit(f"ALERT {key} could not be written once")
    log(f"aligned {len(res['entries'])} of {len(train)} training clips in {time.time() - t0:.0f} s "
        f"(unalignable {res['unalignable']}); sha256 {hashlib.sha256(blob).hexdigest()}")
    return 0


# ---- training items -------------------------------------------------------------------------------------------------

class Negatives:
    """The training negative sets: signing items, and rest items **with the spelling hand visible in this (swapped)
    extraction** (a hand-less rest segment only repeats the no-hand share); the negative-dev participants' items leave
    training and are kept apart: ``dev`` (their lexical clips, which select the checkpoint) and ``dev_rest`` (their
    visible-hand rest segments, tracked). How2Sign is never negative-dev."""

    def __init__(self, payloads_by_set: dict, d: dict, v3: dict, dev_people: set):
        self.corpora, self.items = {}, dict(neg_sign=[], neg_sign_h2s=[], neg_rest=[])
        self.dev, self.dev_rest, self.rest_without_hand = [], [], 0
        for name, payloads in sorted(payloads_by_set.items()):
            corpus = L1.Corpus(payloads, {"train"}, d, fixed_split="train", keep_all=True)
            self.corpora[name] = corpus
            h2s = name.startswith("h2s")
            for e in corpus.entries:
                rec = corpus.shards[e.shard].index["clips"][e.clip]
                kind = kind_of(rec["video_name"])
                if not h2s and kind != "whole":
                    _, _, left, right = corpus.shards[e.shard].clip(e.clip)
                    if not spelling_present(left, right).any():
                        self.rest_without_hand += 1
                        continue
                if not h2s and e.signer in dev_people:
                    (self.dev if kind == "whole" else self.dev_rest).append((name, e))
                    continue
                key = "neg_sign_h2s" if h2s else ("neg_sign" if kind == "whole" else "neg_rest")
                self.items[key].append((name, e))

    def counts(self) -> dict:
        return dict({k: len(v) for k, v in self.items.items()}, dev=len(self.dev), dev_rest=len(self.dev_rest),
                    rest_without_hand_dropped=self.rest_without_hand)


class V3Items:
    """One epoch's mixed items (``F3.epoch_plan``): features computed on the fly, augmented; positives carry v2's
    post-augmentation positive check (a labelled item must still show the spelling hand)."""

    def __init__(self, corpus, train, alignment: dict, negatives: Negatives, aug: dict, v3: dict, seed: int):
        self.corpus, self.train, self.aug, self.v3, self.seed = corpus, train, aug, v3, seed
        self.negatives = negatives
        cap = float(v3["alignment"]["max_reading_cer"])
        self.aligned = [k for k, e in enumerate(train)
                        if (a := alignment.get(f"{e.shard}:{e.clip}")) and a["reading_cer"] <= cap
                        and F3.word_runs(token_text(e))]
        self.alignment = alignment
        self.plan: list[tuple[str, int]] = []
        self.epoch = 0

    def pools(self) -> dict:
        n = len(self.aligned)
        return dict(crop=n, held=n, no_hand=len(self.train), **{k: len(v) for k, v in self.negatives.items.items()})

    def new_epoch(self, epoch: int, rng) -> None:
        self.epoch = epoch
        self.plan = F3.epoch_plan(len(self.train), self.pools(), self.v3["mix"], rng)

    def __len__(self):
        return len(self.plan)

    def length(self, k: int) -> int:
        """Planned frames (before stretch) of item k, for batching."""
        kind, i = self.plan[k]
        if kind in ("full", "no_hand"):
            return self.train[i].frames
        if kind in ("crop", "held"):
            # an estimate for batching (a crop never exceeds its clip; a hold adds at most held.seconds[1])
            e = self.train[self.aligned[i]]
            per_token = e.frames / max(1, len(e.ids))
            if kind == "crop":
                return min(e.frames, int(self.v3["crop"]["max_letters"] * per_token) + 20)
            return min(e.frames, int(3 * per_token) + 20) + int(self.v3["held"]["seconds"][1] * FF.TARGET_FPS) + 1
        name, e = self.negatives.items[kind][i]
        return min(e.frames, self.corpus.max_frames)

    def _positive(self, x, ids, clean):
        if L1.positive_ok(x, ids, self.corpus):
            return x, ids, L1.CHECK_OK
        x = clean()
        if x is not None and L1.positive_ok(x, ids, self.corpus):
            return x, ids, L1.CHECK_REVERTED
        return np.zeros((max(1, len(x) if x is not None else 1), FF.feature_dim_v2(self.corpus.joints)),
                        dtype=np.float32), [], L1.CHECK_LABEL_DROPPED

    def __getitem__(self, k):
        kind, i = self.plan[k]
        rng = np.random.default_rng((self.seed, self.epoch, k))
        mf = self.corpus.max_frames
        if kind == "full":
            e = self.train[i]
            x = self.corpus.features(e, rng=rng, aug=self.aug)
            return self._positive(x, e.ids, lambda: self.corpus.features(e))
        if kind == "no_hand":
            return self.corpus.features(self.train[i], control="no_hand", rng=rng), [], L1.CHECK_OK
        if kind in ("crop", "held"):
            e = self.train[self.aligned[i]]
            spans = self.alignment[f"{e.shard}:{e.clip}"]["spans"]
            lo, hi = self.v3[kind]["margin_frames"]
            if kind == "crop":
                c = self.v3["crop"]
                ij = F3.pick_crop(token_text(e), rng, c["max_letters"], c["p_single"])
                i0, j0 = ij
                rec, got = crop_item(self.corpus, e, spans, i0, j0, int(rng.integers(lo, hi + 1)),
                                     int(rng.integers(lo, hi + 1)))
                ids = e.ids[i0:j0 + 1]
            else:
                rec, got, ids = held_example(self.corpus, e, spans, rng, self.v3["held"], (lo, hi))
            if got is None:
                return np.zeros((1, FF.feature_dim_v2(self.corpus.joints)), dtype=np.float32), [], L1.CHECK_LABEL_DROPPED
            pose, left, right, times = got
            x = features_of(self.corpus, rec, pose, left, right, times, aug=self.aug, rng=rng)[:mf]
            return self._positive(x, ids, lambda: features_of(self.corpus, rec, pose, left, right, times)[:mf])
        name, e = self.negatives.items[kind][i]
        corpus = self.negatives.corpora[name]
        x = corpus.features(e, rng=rng, aug=self.aug)
        if len(x) > mf:
            s = int(rng.integers(0, len(x) - mf + 1))
            x = x[s:s + mf]
        return x, [], L1.CHECK_OK


def check_pools(data, n_train: int, mix: dict) -> None:
    if len(data.aligned) < MIN_ALIGNED_SHARE * n_train:
        raise SystemExit(f"ALERT only {len(data.aligned)} of {n_train} training clips have a usable alignment")
    empty = [k for k, share in mix.items() if share > 0 and k != "full" and data.pools().get(k, 0) <= 0]
    if empty:
        raise SystemExit(f"ALERT empty pools for {empty}: a kind of the mix would drop out")


def ctc_loss_v3(log_probs, lengths, targets):
    """CTC summed over the batch, divided by (target tokens + empty-target items): an empty target (a negative) weighs
    as one token, so a batch of negatives is not scaled up by dividing by max(1, 0)."""
    import torch
    import torch.nn.functional as Fn
    from signtranslator.models.fingerspelling_ctc import BLANK
    flat = torch.tensor([i for t in targets for i in t], dtype=torch.long, device=log_probs.device)
    tl = torch.tensor([len(t) for t in targets], dtype=torch.long, device=log_probs.device)
    loss = Fn.ctc_loss(log_probs.transpose(0, 1), flat, lengths, tl, blank=BLANK, reduction="sum", zero_infinity=True)
    return loss / max(1, int(tl.sum()) + sum(1 for t in targets if not t))


def letters_per_item(readings) -> float:
    return float(np.mean([len(L1.letters_only(r)) for r in readings])) if readings else float("nan")


def dev_false_alarms(model, negatives, items, device: str) -> float:
    """Letters per item over negative-dev items (pooled across their sets)."""
    from signtranslator.models import fingerspelling_ctc  # noqa: F401  (torch present)
    letters, n = 0, 0
    for name in sorted({nm for nm, _ in items}):
        ents = [e for nm, e in items if nm == name]
        letters += sum(len(L1.letters_only(r)) for r in L1.read(model, negatives.corpora[name], ents, False, device))
        n += len(ents)
    return letters / n if n else float("nan")


def select_checkpoint(history: list[dict], max_fa: float) -> int | None:
    """The dev-best epoch: lowest dev CER among evaluated epochs whose dev false alarms (letters per negative-dev
    LEXICAL clip) are at most ``max_fa`` (ties: earlier). None when no epoch qualifies: the run FAILS (no fallback)."""
    evals = [h for h in history if "dev_cer" in h]
    ok = [h for h in evals if h["dev_false_alarm"] == h["dev_false_alarm"] and h["dev_false_alarm"] <= max_fa]
    if not ok:
        return None
    pick = min(ok, key=lambda h: (h["dev_cer"], h["epoch"]))
    return int(pick["epoch"]) + 1


def load_alignment(store, run: str, manifest: dict) -> tuple[dict, str]:
    blob = store.get(alignment_key(run))
    a = json.loads(gzip.decompress(blob))
    if a["v2_checkpoint_sha256"] != V2_CHECKPOINT_SHA256 or a["cache_digest"] != cache_digest(manifest):
        raise SystemExit("ALERT the alignment was not made from the pinned v2 checkpoint and this cache")
    return a["entries"], hashlib.sha256(blob).hexdigest()


def cmd_train(args) -> int:
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    sha = declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    split_dir = Path(args.split_dir)
    d = V2.localise(cfg, split_dir)
    shas = V2.check_split_dir(split_dir)
    tr, aug, v3 = cfg["train"], cfg["augment"], cfg["v3"]
    store = L1.r2_store()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    if store.list(run_prefix + "/"):
        raise SystemExit(f"ALERT {run_prefix} already holds objects: a run name is used once")
    t0 = time.time()
    corpus, manifest = positives_corpus(store, d, aug)
    train = [e for e in corpus.entries if e.split == "train"]
    dev = [e for e in corpus.entries if e.split == "dev"]
    held_out = set(json.loads(Path(d["heldout_persons"]).read_text()))
    signer_sets = FSB.check_signer_disjoint(
        [dict(signer_key=e.signer, split="train", split_used=e.split) for e in corpus.entries]
        + [dict(signer_key=k, split="test", split_used="test") for k in held_out])
    if not signer_sets["disjoint"]:
        raise SystemExit("ALERT train, dev and test signers are not disjoint")
    alignment, alignment_sha = load_alignment(store, args.run, manifest)
    sets = sets_manifest()
    negatives = Negatives({n.split("/")[0]: load_set(store, n, sets) for n in v3["negatives"]["train_sets"]}, d, v3,
                          negdev_people(sets, v3))
    log(f"loaded in {time.time() - t0:.0f} s: train {len(train)} dev {len(dev)}; negatives {negatives.counts()}")
    data = V3Items(corpus, train, alignment, negatives, aug, v3, tr["seed"])
    check_pools(data, len(train), v3["mix"])
    manifest.update(config=cfg, config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                    clips=dict(train=len(train), dev=len(dev)), signers=signer_sets["signers"], dropped=corpus.dropped,
                    git=L1.git_commit(), torch=torch.__version__, run=args.run, data_attribution=FSB.ATTRIBUTION,
                    rule_sha256=sha, code_digest=code_digest(), split_sha256=shas, alignment_sha256=alignment_sha,
                    aligned_usable=len(data.aligned), negatives=negatives.counts(),
                    negative_sets={n: sets["sets"][n] for n in v3["negatives"]["train_sets"]},
                    test_signers_checked_from_index=len(held_out))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    keys = L1.training_phrase_keys(corpus, train)
    (out / "train_prompt_hashes.json").write_text(json.dumps(keys))
    (out / "train_tokens.json").write_text(json.dumps(L1.train_tokens(corpus, train)))
    for name in ("manifest.json", "train_prompt_hashes.json", "train_tokens.json"):
        L1.put_or_fail(store, f"{run_prefix}/{name}", (out / name).read_bytes())

    torch.manual_seed(tr["seed"])
    device = args.device
    model = L1.build_model(cfg["model"], False, d["max_frames"], corpus.input_dim(False)).to(device)
    mean, std = L1.fit_normaliser(corpus, train, False, 3000, tr["seed"])
    model.set_normaliser(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"], betas=(0.9, 0.98))
    rng = np.random.default_rng(tr["seed"])
    data.new_epoch(0, np.random.default_rng((tr["seed"], 0)))
    per_epoch = len(L1.make_batches([min(d["max_frames"], int(data.length(k) * aug["stretch"][1]) + 1)
                                     for k in range(len(data))], tr["frames_per_batch"], np.random.default_rng(0)))
    total = per_epoch * tr["epochs"]
    budget = tr["budget_hours"] * 3600
    started = time.time()
    step, history, infeasible, last_lr, checks = 0, [], 0, None, {}
    kinds_seen = {}
    amp = device.startswith("cuda")
    for epoch in range(tr["epochs"]):
        data.new_epoch(epoch, np.random.default_rng((tr["seed"], epoch)))
        for kind, _ in data.plan:
            kinds_seen[kind] = kinds_seen.get(kind, 0) + 1
        lengths = [min(d["max_frames"], int(data.length(k) * aug["stretch"][1]) + 1) for k in range(len(data))]
        batches = L1.make_batches(lengths, tr["frames_per_batch"], rng)
        model.train()
        for batch in L1.loader(data, batches, tr["workers"]):
            x, lens, ids = batch[0], batch[1], batch[2]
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
            loss = ctc_loss_v3(lp, lens, ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            step += 1
            if step % 200 == 0:
                history.append(dict(step=step, epoch=epoch, loss=float(loss.detach()), lr=last_lr))
            if time.time() - started > budget:
                break
        spent = time.time() - started
        log(f"epoch {epoch + 1}/{tr['epochs']} steps {step} elapsed {spent:.0f} s ctc-impossible {infeasible}")
        last = time.time() - started > budget or epoch + 1 == tr["epochs"]
        if (epoch + 1) % tr["eval_every_epochs"] == 0 or last:
            hyps = L1.read(model, corpus, dev, False, device)
            dev_cer = M.cer([e.prompt for e in dev], hyps)
            dev_fa = dev_false_alarms(model, negatives, negatives.dev, device)
            dev_rest = dev_false_alarms(model, negatives, negatives.dev_rest, device)
            history.append(dict(step=step, epoch=epoch, dev_cer=dev_cer, dev_false_alarm=dev_fa,
                                dev_rest_false_alarm=dev_rest, elapsed=spent))
            ck = dict(model=model.state_dict(), config=model.config.to_dict(), use_z=False, epoch=epoch, step=step,
                      dev_cer=dev_cer, dev_false_alarm=dev_fa, run=args.run, data_attribution=FSB.ATTRIBUTION,
                      manifest_sha256=hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())
            buf = io.BytesIO()
            torch.save(ck, buf)
            L1.put_or_fail(store, f"{run_prefix}/checkpoints/epoch-{epoch + 1:03d}.pt", buf.getvalue())
            log(f"eval epoch {epoch + 1}: dev CER {dev_cer:.4f}, dev false alarms {dev_fa:.3f} letters/item")
        if last:
            break
    (out / "metrics.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    best = select_checkpoint(history, float(v3["selection"]["max_dev_false_alarm_letters"]))
    summary = dict(run=args.run, positive_check=checks, best_epoch=best, steps=step, elapsed=time.time() - started,
                   ctc_impossible_items=infeasible, final_lr=last_lr, peak_lr=tr["lr"], items_per_kind=kinds_seen,
                   selection=v3["selection"], data_attribution=FSB.ATTRIBUTION,
                   status="selected" if best is not None else
                   "FAILED: no evaluated epoch has dev lexical false alarms within the bound")
    (out / "best.json").write_text(json.dumps(summary, indent=1))
    L1.put_or_fail(store, f"{run_prefix}/metrics.jsonl", (out / "metrics.jsonl").read_bytes())
    L1.put_or_fail(store, f"{run_prefix}/best.json", (out / "best.json").read_bytes())
    if best is None:
        raise SystemExit("ALERT the run FAILED its checkpoint rule: no epoch within the dev false-alarm bound "
                         "(best.json records it; preflight refuses this run)")
    log(f"train done: {step} steps, selected epoch {best}")
    return 0


def cmd_start(args) -> int:
    sha = declared_rule(declared_sha=args.declared_sha)
    store = L1.r2_store()
    payload = json.dumps(dict(run=args.run, git=L1.git_commit(), config=str(args.config), rule_sha256=sha,
                              code_digest=code_digest(),
                              config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                              started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), smoke="ok",
                              data_attribution=FSB.ATTRIBUTION), indent=1, sort_keys=True).encode()
    if L1.put_or_fail(store, f"{RUN_PREFIX}/started/{args.run}.json", payload) != "written":
        raise SystemExit(f"ALERT the start marker of {args.run} already exists")
    log(f"start marker written for {args.run}")
    return 0


# ---- smoke ----------------------------------------------------------------------------------------------------------

def uniform_spans(frames: int, n: int) -> list[dict]:
    """Smoke only: evenly spaced token spans (no model), the shape forced alignment returns."""
    edges = np.linspace(0, frames, n + 1)
    out = []
    for k in range(n):
        a, b = int(edges[k]), max(int(edges[k]), int(edges[k + 1]) - 1)
        out.append(dict(first=a, last=b, peak=(a + b) // 2, lo=a, hi=b))
    return out


def cmd_smoke(args) -> int:
    """A tiny model on the v3 item mix (two positive shards, one shard of each training negative set, evenly spaced
    smoke spans): every item kind is built, and the loss must fall."""
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    cfg = L1.load_config(args.config)
    d = V2.localise(cfg, Path(args.split_dir))
    store = L1.r2_store()
    keys = V2.smoke_keys(store, d)
    corpus = L1.Corpus([store.get(k) for k in keys], {"train", "dev"}, d, stretch_max=cfg["augment"]["stretch"][1])
    train = [e for e in corpus.entries if e.split == "train"][:cfg["smoke"]["clips"]]
    alignment = {f"{e.shard}:{e.clip}": dict(spans=uniform_spans(e.frames, len(e.ids)), frames=e.frames,
                                             reading_cer=0.0) for e in train}
    sets = sets_manifest()
    neg = {}
    for n in cfg["v3"]["negatives"]["train_sets"]:
        s = sets["sets"][n][0]
        b = store.get(s["key"])
        if hashlib.sha256(b).hexdigest() != s["sha256"]:
            raise SystemExit(f"ALERT {s['key']} differs from its pin")
        neg[n.split("/")[0]] = [b]
    negatives = Negatives(neg, d, cfg["v3"], negdev_people(sets, cfg["v3"]))
    data = V3Items(corpus, train, alignment, negatives, cfg["augment"], cfg["v3"], 0)
    sm = cfg["smoke"]
    model = L1.build_model(sm["model"], False, d["max_frames"], corpus.input_dim(False)).to(args.device)
    mean, std = L1.fit_normaliser(corpus, train, False, 16, 0)
    model.set_normaliser(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=sm["lr"])
    data.new_epoch(0, np.random.default_rng(0))
    kinds = sorted({k for k, _ in data.plan})
    losses = []
    for step in range(sm["steps"]):
        idx = [int(i) for i in np.random.default_rng(step).choice(len(data), size=8, replace=False)]
        items = [data[i] for i in idx]
        x, lens, ids, _ = L1.collate(items)
        lp = model(x.to(args.device), lens.to(args.device))
        loss = ctc_loss_v3(lp, lens.to(args.device), ids)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    first, last_ = float(np.mean(losses[:5])), float(np.mean(losses[-5:]))
    log(f"smoke: kinds {kinds}; loss {first:.3f} -> {last_:.3f}")
    if set(kinds) != set(k for k, s in cfg["v3"]["mix"].items() if s > 0):
        raise SystemExit(f"ALERT smoke: item kinds {kinds} miss some of the mix")
    if not last_ < first * (1 - sm["min_loss_drop"]):
        raise SystemExit("ALERT smoke: the loss did not fall enough")
    return 0


# ---- gates ------------------------------------------------------------------------------------------------------------

GATES_V3 = dict(
    g1_letters_hi=0.25, g2_min_graded=20, g2_min_count=50, g2_min_recall=0.80, g2_min_precision=0.80,
    g0_max_gap=0.05, g0_abs_margin=0.05, g0_min_clips=V2.G0_MIN_CLIPS,
    g3a_max_letters=0.5, g3a_min_cer=0.95, g3a_constant_max_letters=0.2,
    g3b_held_max_letters=1.2, g3b_held_min_correct=0.70, g3b_held_min_clips=200,
    g3c_min_cer=0.80, g3c_chance_margin=0.10, g3e_max_rise=0.05,
    g3f_rest_max_letters=0.5, g3g_frozen_max_letters=1.2,
    g4_max_rise=0.10, g4_min_clips=100, g4b_max_rise=0.10,
    gi_min_lower=0.80, gi_min_clips=200, usable_min_share=0.70,
    gx_min_lower=0.60, gx_min_exactly_one=0.85, gx_clips=93, gx_min_source_accuracy=0.5,
    gf_rest_max_letters=0.1, gf_lex_max_letters=0.3, gf_min_items=1000, style_pair_max_rise=0.1,
    gf_lex_visible_max_letters=0.3, gf_lex_visible_min_items=1500)


def gates_v3(result: dict, g: dict = GATES_V3) -> dict:
    """Pass/fail of every v3 gate (rule section 3); a missing input fails its gate. Report-only measures (FLEURS, G5,
    How2Sign c04, 2M-Flores, letter-handshape signs, v2's still control) carry no verdict."""
    c = result.get("controls", {})
    lo_hi = ((result.get("letters_only") or {}).get("person_t") or {}).get("hi")
    lo_hi = float("inf") if lo_hi is None else lo_hi
    base = result["in_domain"]["cer"]
    graded = V2.graded_letters(result["per_letter"], dict(g2_min_count=g["g2_min_count"],
                                                          g2_min_recall=g["g2_min_recall"],
                                                          g2_min_precision=g["g2_min_precision"]), "A")

    def ctl(name, key):
        return (c.get(name) or {}).get(key)
    held = result.get("held_peak") or {}
    gi = result.get("gi") or {}
    gx = result.get("gx") or {}
    gf = result.get("gf") or {}
    g0 = result.get("g0") or {}

    def fa(name, style):
        return ((gf.get(name) or {}).get(style) or {}).get("letters_per_item")

    def fa_n(name, style):
        return ((gf.get(name) or {}).get(style) or {}).get("items", 0)

    def le(v, bound):
        return v is not None and v == v and v <= bound

    def ge(v, bound):
        return v is not None and v == v and v >= bound
    at = result.get("alignment_test") or {}
    usable_ok = at.get("clips", 0) > 0 and at.get("usable", 0) >= g["usable_min_share"] * at["clips"]
    passed = dict(
        G1=lo_hi <= g["g1_letters_hi"],
        G2=len(graded) >= g["g2_min_graded"],
        G0=g0.get("clips_in_bounds", 0) >= g["g0_min_clips"] and le(g0.get("gap_hi"), g["g0_max_gap"])
        and le(g0.get("cer_ours_hi"), g["g1_letters_hi"] + g["g0_abs_margin"]),
        G3a=le(ctl("no_hand", "letters_per_clip"), g["g3a_max_letters"]) and (ctl("no_hand", "cer") or 0) >= g["g3a_min_cer"],
        G3a_constant=le(ctl("constant", "letters_per_clip"), g["g3a_constant_max_letters"]),
        G3b_held=usable_ok and held.get("clips", 0) >= g["g3b_held_min_clips"]
        and le(((held.get("person_t") or {}).get("letters_per_clip") or {}).get("hi"), g["g3b_held_max_letters"])
        and ge(((held.get("person_t") or {}).get("correct_share") or {}).get("lo"), g["g3b_held_min_correct"]),
        G3c=ctl("shuffled", "cer") is not None and ctl("shuffled", "cer") >= g["g3c_min_cer"]
        and ctl("shuffled", "cer") >= result["chance_cer"] - g["g3c_chance_margin"],
        G3e=all(le(ctl(n, "cer"), base + g["g3e_max_rise"]) for n in ("distractor", "distractor_raised")),
        G3f=le(ctl("rest_hand", "letters_per_clip"), g["g3f_rest_max_letters"]),
        G3g_frozen=le(ctl("frozen_shape", "letters_per_clip"), g["g3g_frozen_max_letters"]),
        G4=(result.get("slow_rate") or {}).get("clips", 0) >= g["g4_min_clips"]
        and le(result["slow_rate"]["cer"], result["slow_rate"]["cer_unstretched_same_clips"] + g["g4_max_rise"]),
        G4b=le((result.get("fast_rate") or {}).get("cer"), base + g["g4b_max_rise"]),
        GI=usable_ok and gi.get("clips", 0) >= g["gi_min_clips"]
        and ge(((gi.get("person_t") or {}).get("accuracy") or {}).get("lo"), g["gi_min_lower"]),
        GX=gx.get("clips") == g["gx_clips"] and (gx.get("wilson_lower") or 0) >= g["gx_min_lower"]
        and (gx.get("exactly_one_share") or 0) >= g["gx_min_exactly_one"]
        and all(ge(((gx.get("by_source") or {}).get(src) or {}).get("accuracy"), g["gx_min_source_accuracy"])
                for src in ("asllvd", "wlasl")),
        GF_lex_visible=fa_n("aslc_lex_visible", "clean") >= g["gf_lex_visible_min_items"]
        and le(fa("aslc_lex_visible", "clean"), g["gf_lex_visible_max_letters"]),
        GF_rest=fa_n("aslc_rest", "clean") >= g["gf_min_items"] and le(fa("aslc_rest", "clean"), g["gf_rest_max_letters"]),
        GF_lex=fa_n("aslc_lex", "clean") >= g["gf_min_items"] and le(fa("aslc_lex", "clean"), g["gf_lex_max_letters"]),
        style_pair=all(fa(n, "clean") is not None and fa(n, "swap") is not None
                       and le(fa(n, "clean") - fa(n, "swap"), g["style_pair_max_rise"])
                       for n in ("aslc_rest", "aslc_lex")))
    return dict(passed=passed, all_passed=all(passed.values()), graded_letters=graded)


# ---- validation reads ------------------------------------------------------------------------------------------------

def held_peak_control(corpus, e, spans, outcomes: dict | None = None):
    """G3b': every frame replaced by the raw frame chosen by :func:`held_choice` for the clip's middle letter (the hand
    present, nearest the v2-aligned peak + HOLD_OFFSET_FRAMES, at most HOLD_MAX_DISTANCE_FRAMES away); None when no
    such frame exists (the outcome is counted in ``outcomes``)."""
    text = token_text(e)
    letters = letter_tokens(e)
    if not letters:
        return None
    k = letters[len(letters) // 2]
    rec, pose, left, right, times = clip_landmarks(corpus, e)
    p, why = held_choice(rec, pose, left, right, times, spans[k])
    if outcomes is not None:
        outcomes[why] = outcomes.get(why, 0) + 1
    if p is None:
        return None
    t = len(pose)
    x = features_of(corpus, rec, pose[[p] * t], left[[p] * t], right[[p] * t], times)
    return x, text[k]


def gi_crop(corpus, e, spans, rng):
    """GI: one letter of the clip (seeded), margins 3-10 frames inside its neighbour-safe limits; ``"no_hand"`` when
    the spelling hand is absent on every frame of the crop (counted in the result, not scored)."""
    text = token_text(e)
    letters = letter_tokens(e)
    if not letters:
        return None
    k = letters[int(rng.integers(len(letters)))]
    rec, got = crop_item(corpus, e, spans, k, k, int(rng.integers(3, 11)), int(rng.integers(3, 11)))
    if got is None:
        return None
    pose, left, right, times = got
    if not spelling_present(left, right).any():
        return "no_hand"                       # counted, not scored: a crop without the hand cannot hold a letter
    return features_of(corpus, rec, pose, left, right, times), text[k]


def gi_and_held(model, corpus, entries, aligned: dict, device: str, seed: int = 20261227) -> tuple[dict, dict]:
    """GI (one seeded crop per clip) and G3b' (the held middle letter) on ``entries``, with person-level Student-t
    bounds (persons are the gates' units, as in G1); Wilson bounds and exactly-one shares are reported (point
    estimates by design for G3b')."""
    rng = np.random.default_rng(seed)
    gi_x, gi_t, gi_p, hp_x, hp_t, hp_p = [], [], [], [], [], []
    skipped, outcomes = dict(gi_no_letter=0, gi_no_hand=0), {}
    for e in entries:
        spans = aligned[f"{e.shard}:{e.clip}"]["spans"]
        got = gi_crop(corpus, e, spans, rng)
        if got is None:
            skipped["gi_no_letter"] += 1
        elif isinstance(got, str):
            skipped["gi_no_hand"] += 1
        else:
            gi_x.append(got[0])
            gi_t.append(got[1])
            gi_p.append(e.signer)
        got = held_peak_control(corpus, e, spans, outcomes)
        if got is not None:
            hp_x.append(got[0])
            hp_t.append(got[1])
            hp_p.append(e.signer)
    gr = read_features(model, gi_x, device)
    gi = letter_reads(gr, gi_t)
    gi["person_t"] = dict(accuracy=person_bounds(gi_p, [L1.letters_only(r) == t for r, t in zip(gr, gi_t)]))
    gi["skipped"] = skipped
    hr = read_features(model, hp_x, device)
    hp = letter_reads(hr, hp_t)
    lo = [L1.letters_only(r) for r in hr]
    held = dict(clips=hp["clips"], correct_share=hp["accuracy"],
                letters_per_clip=float(np.mean([len(r) for r in lo])) if lo else None,
                exactly_one_share=hp["exactly_one_share"], hold_outcomes=outcomes,
                person_t=dict(letters_per_clip=person_bounds(hp_p, [len(r) for r in lo]),
                              correct_share=person_bounds(hp_p, [r == t for r, t in zip(lo, hp_t)])))
    return gi, held


def read_features(model, xs: list, device: str) -> list[str]:
    """Readings of feature arrays (windowed when longer than V2.WINDOW)."""
    short = {k: x for k, x in enumerate(xs) if len(x) and len(x) <= V2.WINDOW}
    out = [""] * len(xs)
    for k, x in enumerate(xs):
        if len(x) > V2.WINDOW:
            out[k] = V2.greedy_from_log_probs(V2.windowed_log_probs(model, x, device=device))
    for k, r in V2.batched_short_reads(model, short, device).items():
        out[k] = r
    return out


def t_lower(values, conf: float = 0.975) -> dict:
    """Student-t lower bound of the mean of per-person values (as V2.t_upper, the other side)."""
    up = V2.t_upper(values, conf)
    if up.get("hi") is None:
        return dict(up, lo=None)
    return dict(up, lo=2 * up["mean"] - up["hi"])


def person_bounds(persons, values) -> dict:
    """Per-person means of ``values`` and their Student-t interval (lo, hi) over persons."""
    by = {}
    for p, v in zip(persons, values):
        by.setdefault(p, []).append(float(v))
    means = [float(np.mean(v)) for _, v in sorted(by.items())]
    t = t_lower(means)
    return dict(persons=len(by), mean=t.get("mean"), lo=t.get("lo"), hi=t.get("hi"),
                per_person={p: dict(mean=float(np.mean(v)), n=len(v)) for p, v in sorted(by.items())})


def letter_reads(readings, truth) -> dict:
    """Isolated-letter scoring: correct = the letters-only reading is exactly the letter; exactly-one share."""
    lo = [L1.letters_only(r) for r in readings]
    correct = sum(1 for r, t in zip(lo, truth) if r == t)
    n = len(truth)
    per = {}
    for r, t in zip(lo, truth):
        p = per.setdefault(t, [0, 0])
        p[0] += r == t
        p[1] += 1
    return dict(clips=n, correct=correct, accuracy=correct / n if n else None,
                wilson_lower=F3.wilson_lower(correct, n), exactly_one_share=float(np.mean([len(r) == 1 for r in lo])) if n else None,
                empty_share=float(np.mean([len(r) == 0 for r in lo])) if n else None,
                per_letter={k: dict(correct=v[0], clips=v[1]) for k, v in sorted(per.items())})


def false_alarms(model, corpus, entries, device: str) -> dict:
    readings = V2.read_all(model, corpus, entries, device)
    letters = [len(L1.letters_only(r)) for r in readings]
    seconds = sum(e.frames / FF.TARGET_FPS for e in entries)
    return dict(items=len(entries), letters_per_item=float(np.mean(letters)) if letters else None,
                share_emitting=float(np.mean([n > 0 for n in letters])) if letters else None,
                letters_per_s=float(sum(letters) / max(seconds, 1e-9)) if letters else None)


def gate_corpus(payloads, d):
    return L1.Corpus(payloads, {"gate"}, d, fixed_split="gate", keep_all=True)


REST_KINDS = ("rest-start", "rest-end")
#: GF reads: (output name, item kinds, only items whose spelling hand is visible in the CLEAN extraction). Most ASL
#: Citizen rest segments show no hand at all (webcam framing: 3% presence at the end, 18% at the start), so GF-rest
#: gates the segments with the hand visible on at least one clean frame (the same segments in both styles); all
#: segments are reported.
GF_GROUPS = (("aslc_gate", (("aslc_rest", REST_KINDS, "any_visible"), ("aslc_rest_all_report", REST_KINDS, None),
                            ("aslc_lex", ("whole",), None), ("aslc_lex_visible", ("whole",), "lex_visible"))),
             ("aslc_gate_lettershape", (("aslc_lettershape_report", ("whole",), None),)),
             ("h2s_report_c04", (("h2s_c04_report", ("whole",), None),)))
#: GF-lex-visible: lexical gate clips whose spelling hand, in the CLEAN extraction, is present on at least
#: LEX_VISIBLE_SHARE of the frames between its first and last visible frame, and on at least LEX_VISIBLE_MIN_FRAMES
#: frames (fixed from landmark counts only: 1,529 of 1,944 clips; whole-clip presence >= 0.8 would keep 5, because
#: ASL Citizen's webcam framing loses the hands at rest at both ends of every clip).
LEX_VISIBLE_SHARE, LEX_VISIBLE_MIN_FRAMES = 0.8, 15


def visibility(left, right) -> tuple[float, int]:
    """(presence share between the first and last visible frame, visible frames) of the spelling hand."""
    p = spelling_present(left, right)
    idx = np.flatnonzero(p)
    if not len(idx):
        return 0.0, 0
    return float(p[idx[0]:idx[-1] + 1].mean()), int(p.sum())


def passes(rule: str | None, left, right) -> bool:
    if rule is None:
        return True
    share, frames = visibility(left, right)
    if rule == "any_visible":
        return frames > 0
    if rule == "lex_visible":
        return share >= LEX_VISIBLE_SHARE and frames >= LEX_VISIBLE_MIN_FRAMES
    raise ValueError(rule)


def item_key(video_name: str) -> str:
    """``<stem>:<kind>`` of ``<stem>:<kind>:<style>``: the same item in both extraction styles."""
    kind_of(video_name)
    return video_name.rsplit(":", 1)[0]


def gf_reads(model, store, d, device, sets) -> dict:
    """GF (held-out ASL Citizen signers: visible rest segments and lexical signs; all rest segments and letter-handshape
    signs reported) and How2Sign c04 (report), each set read in both extraction styles."""
    out = {}
    for base, groups in GF_GROUPS:
        corpora = {style: gate_corpus(load_set(store, f"{base}/{style}", sets), d) for style in ("clean", "swap")}
        clean = corpora["clean"]
        keep = {rule: set() for _, _, rule in groups if rule}          # decided on the CLEAN extraction, by item
        for e in clean.entries:
            rec, _, left, right = clean.shards[e.shard].clip(e.clip)
            for rule in keep:
                if passes(rule, left, right):
                    keep[rule].add(item_key(rec["video_name"]))
        for style, corpus in corpora.items():
            for name, kinds, rule in groups:
                ents = []
                for e in corpus.entries:
                    vn = corpus.shards[e.shard].index["clips"][e.clip]["video_name"]
                    if kind_of(vn) in kinds and (rule is None or item_key(vn) in keep[rule]):
                        ents.append(e)
                out.setdefault(name, {})[style] = false_alarms(model, corpus, ents, device)
    return out


def gx_read(model, store, d, device, sets) -> dict:
    blob = store.get(sets["gx"]["key"])
    if hashlib.sha256(blob).hexdigest() != sets["gx"]["sha256"]:
        raise SystemExit("ALERT GX differs from its pin")
    corpus = gate_corpus([blob], d)
    truth = [corpus.shards[e.shard].index["clips"][e.clip]["prompt"] for e in corpus.entries]
    readings = V2.read_all(model, corpus, corpus.entries, device)
    res = letter_reads(readings, truth)
    res["by_source"] = {}
    for src in ("asllvd", "wlasl"):
        ks = [k for k, e in enumerate(corpus.entries) if corpus.shards[e.shard].index["clips"][e.clip]["study"] == src]
        r = letter_reads([readings[k] for k in ks], [truth[k] for k in ks])
        res["by_source"][src] = {k: r[k] for k in ("clips", "correct", "accuracy", "exactly_one_share")}
    signers = [corpus.shards[e.shard].index["clips"][e.clip]["signer_id"] for e in corpus.entries]
    ok = [L1.letters_only(r) == t for r, t in zip(readings, truth)]
    res["signer_clustered_report"] = person_bounds(signers, ok)     # 5 signers: report (wide by construction)
    return res


def flores2m_read(model, store, d, device, sets) -> dict | None:
    """2M-Flores (report only): term CER by v2's ordered alignment, false alarms on sentences without spelled words."""
    pin = sets.get("flores2m")
    if not pin:
        return None
    corpus = gate_corpus([store.get(pin["key"])], d)
    sentences = []
    for e in corpus.entries:
        rec = corpus.shards[e.shard].index["clips"][e.clip]
        sentences.append(dict(terms=[t for t in rec["prompt"].split(V2.TERM_SEP) if t], signer=rec["signer_id"],
                              document=rec["video_name"].split("|")[0], id=rec["video_name"],
                              seconds=rec["frames"] / rec["fps"]))
    readings = V2.read_all(model, corpus, corpus.entries, device)
    return V2.fleurs_scores(sentences, readings)


def preflight(store, d: dict, run_prefix: str) -> dict:
    """Every metadata- and SHA-only check of the declared read, BEFORE the once-only marker: the run's checkpoint, the
    frozen v2 checkpoint, every pinned set (present, SHA-256, item count), GX's count and letters against its committed
    selection, FLEURS and G5 pins and FLEURS reconciliation, the G0 extraction manifest."""
    best_key = f"{run_prefix}/best.json"
    if not store.exists(best_key):
        raise SystemExit("ALERT preflight: no best.json")
    best = json.loads(store.get(best_key))
    if best.get("best_epoch") is None or not store.exists(f"{run_prefix}/checkpoints/epoch-{best['best_epoch']:03d}.pt"):
        raise SystemExit("ALERT preflight: the selected checkpoint is missing")
    if hashlib.sha256(store.get(V2_CHECKPOINT_KEY)).hexdigest() != V2_CHECKPOINT_SHA256:
        raise SystemExit("ALERT preflight: the frozen v2 checkpoint differs from its pin")
    sets = sets_manifest()
    gate_sets = [n for n in sets["sets"] if not n.startswith(("aslc_train", "h2s_train"))]
    counts = check_set_pins(store, sets, gate_sets)
    gx = store.get(sets["gx"]["key"])
    if hashlib.sha256(gx).hexdigest() != sets["gx"]["sha256"]:
        raise SystemExit("ALERT preflight: GX differs from its pin")
    sel = json.loads(GX_SELECTION_FILE.read_text())["counts"]
    recs = FSB.read_index(gx)["clips"]
    want = {**{("asllvd", k): v for k, v in sel["asllvd_per_letter"].items()},
            **{("wlasl", k): v for k, v in sel["wlasl_per_letter"].items()}}
    got = {}
    for r in recs:
        got[(r["study"], r["prompt"])] = got.get((r["study"], r["prompt"]), 0) + 1
    if len(recs) != sel["total"] or got != want:
        raise SystemExit("ALERT preflight: GX does not match its committed selection")
    if sets.get("flores2m") and hashlib.sha256(store.get(sets["flores2m"]["key"])).hexdigest() != sets["flores2m"]["sha256"]:
        raise SystemExit("ALERT preflight: 2M-Flores differs from its pin")
    fb, gb = store.get(V2.FLEURS_KEY), store.get(L1.G5_KEY)
    if hashlib.sha256(fb).hexdigest() != V2.FLEURS_SHA256 or hashlib.sha256(gb).hexdigest() != V2.G5_SHA256:
        raise SystemExit("ALERT preflight: FLEURS or G5 differs from its pin")
    rec = V2.fleurs_reconcile(V2.fleurs_index_sentences(fb), [""] * V2.FLEURS_COUNTS["sentences"])
    if not rec["ok"]:
        raise SystemExit(f"ALERT preflight: FLEURS does not reconcile: {rec['problems']}")
    V2.check_g0_manifest(store)
    return dict(best=best, fleurs=fb, g5=gb, sets=sets, counts=counts)


def cmd_preflight(args) -> int:
    declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    d = V2.localise(cfg, Path(args.split_dir))
    preflight(L1.r2_store(), d, f"{RUN_PREFIX}/runs/{args.run}")
    log("preflight ok")
    return 0


def check_run(manifest: dict, rule_sha: str, split_dir: Path) -> None:
    problems = [k for k, ok in (("rule_sha256", manifest.get("rule_sha256") == rule_sha),
                                ("code_digest", manifest.get("code_digest") == code_digest()),
                                ("split_sha256", manifest.get("split_sha256") == V2.check_split_dir(split_dir)))
                if not ok]
    if problems:
        raise SystemExit(f"ALERT the run does not match the declaration: {problems}")


def cmd_validate(args) -> int:
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    sha = declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    split_dir = Path(args.split_dir)
    d = V2.localise(cfg, split_dir)
    store = L1.r2_store()
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    if store.exists(f"{run_prefix}/validation/validation.json") or store.exists(f"{run_prefix}/validation/started.json"):
        raise SystemExit("ALERT this run was already validated (or a validation started): the read happens once")
    check_run(json.loads(store.get(f"{run_prefix}/manifest.json")), sha, split_dir)
    pre = preflight(store, d, run_prefix)                         # every metadata/SHA check BEFORE the marker
    marker = json.dumps(dict(run=args.run, rule_sha256=sha, code_digest=code_digest(),
                             started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))).encode()
    if L1.put_or_fail(store, f"{run_prefix}/validation/started.json", marker) != "written":
        raise SystemExit("ALERT the validation start marker exists: the read happens once")
    best, sets = pre["best"], pre["sets"]
    ck = torch.load(io.BytesIO(store.get(f"{run_prefix}/checkpoints/epoch-{best['best_epoch']:03d}.pt")),
                    map_location=args.device, weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).to(args.device).eval()
    model.load_state_dict(ck["model"])
    seen_tokens = set(json.loads(store.get(f"{run_prefix}/train_tokens.json")))
    train_prompts = set(json.loads(store.get(f"{run_prefix}/train_prompt_hashes.json")))
    payloads, _ = L1.load_cache(store, d["studies"], ("train",), root=d.get("cache_root"))
    corpus = L1.Corpus(payloads, {"test"}, d)
    del payloads
    test = corpus.entries
    refs = [e.prompt for e in test]
    hyps = V2.read_all(model, corpus, test, args.device)
    lo = [(L1.letters_only(r), L1.letters_only(h)) for r, h in zip(refs, hyps)]
    keep = [k for k, (r, _) in enumerate(lo) if r]
    people = V2.per_person_cer([test[k] for k in keep], [lo[k][0] for k in keep], [lo[k][1] for k in keep])
    result = dict(run=args.run, rule_sha256=sha, code_digest=code_digest(), epoch=best["best_epoch"],
                  dropped=corpus.dropped, in_domain=L1.signer_bootstrap(test, refs, hyps),
                  chance_cer=L1.chance_cer(refs, hyps),
                  letters_only=dict(L1.signer_bootstrap([test[k] for k in keep], [lo[k][0] for k in keep],
                                                        [lo[k][1] for k in keep]),
                                    person_t=V2.t_upper(list(people.values())), per_person=people),
                  per_letter=M.per_char(refs, hyps), seen_unseen=L1.seen_unseen(refs, hyps, seen_tokens),
                  data_attribution=FSB.ATTRIBUTION)
    result["near_miss"] = L1.near_miss_report(result["per_letter"])
    result["controls"] = {}
    for c in L1.CONTROLS + L1.CONTROLS_V2:
        h = V2.read_all(model, corpus, test, args.device, control=c)
        letters = [len(L1.letters_only(x)) for x in h]
        result["controls"][c] = dict(cer=M.cer(refs, h), letters_per_clip=float(np.mean(letters)),
                                     letters_share=float(sum(letters) / max(1, sum(len(r) for r, _ in lo))))
    plan = V2.slow_plan_v2(test)
    sel = [k for k, _ in plan]
    hs = V2.read_all(model, corpus, [test[k] for k in sel], args.device, stretch=[s for _, s in plan]) if sel else []
    result["slow_rate"] = dict(clips=len(sel), cer=M.cer([refs[k] for k in sel], hs) if sel else float("inf"),
                               cer_unstretched_same_clips=M.cer([refs[k] for k in sel], [hyps[k] for k in sel]) if sel else 0.,
                               median_stretch=float(np.median([s for _, s in plan])) if plan else None)
    hf = V2.read_all(model, corpus, test, args.device, stretch=0.5)
    result["fast_rate"] = dict(stretch=0.5, cer=M.cer(refs, hf))
    # GI and G3b': located by the frozen v2 checkpoint's forced alignment of the known test prompts (localisation only)
    v2model = load_v2_checkpoint(store, args.device)
    aligned = align_entries(v2model, corpus, test, args.device)
    del v2model
    cap = float(cfg["v3"]["alignment"]["max_reading_cer"])
    usable = [e for e in test if (a := aligned["entries"].get(f"{e.shard}:{e.clip}")) and a["reading_cer"] <= cap]
    result["alignment_test"] = dict(clips=len(test), aligned=len(aligned["entries"]), usable=len(usable),
                                    usable_share=len(usable) / max(1, len(test)), unalignable=aligned["unalignable"],
                                    max_reading_cer=cap)
    result["gi"], result["held_peak"] = gi_and_held(model, corpus, usable, aligned["entries"], args.device)
    # report only: GI on every alignable test clip (no reading filter)
    alignable = [e for e in test if f"{e.shard}:{e.clip}" in aligned["entries"]]
    result["gi_all_alignable_report"] = gi_and_held(model, corpus, alignable, aligned["entries"], args.device)[0]
    result["gx"] = gx_read(model, store, d, args.device, sets)
    result["gf"] = gf_reads(model, store, d, args.device, sets)
    result["g0"] = V2.g0_read(model, store, d, args.device, train_prompts)
    # report only (disclosed: FLEURS and G5 were read by v2)
    fl = L1.Corpus([pre["fleurs"]], {"gate"}, d, fixed_split="gate", keep_all=True)
    sentences = V2.fleurs_sentences(fl)
    readings = V2.read_all(model, fl, fl.entries, args.device)
    result["report_fleurs"] = dict(V2.fleurs_scores(sentences, readings),
                                   reconciliation=V2.fleurs_reconcile(sentences, readings))
    g5 = L1.Corpus([pre["g5"]], {"g5"}, d, fixed_split="g5", keep_all=True)
    result["report_g5"] = L1.cluster_bootstrap([f"{e.shard}:{e.clip}" for e in g5.entries],
                                               [L1.letters_only(e.prompt) for e in g5.entries],
                                               [L1.letters_only(x) for x in V2.read_all(model, g5, g5.entries, args.device)])
    result["report_flores2m"] = flores2m_read(model, store, d, args.device, sets)
    result["gates"] = gates_v3(result)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    L1.put_or_fail(store, f"{run_prefix}/validation/validation.json", (out / "validation.json").read_bytes())
    log(f"validate done: all passed {result['gates']['all_passed']}; validation.json stored")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("fetch-split")
    c.add_argument("--out-dir", required=True)
    c.set_defaults(func=cmd_fetch_split)
    c = sub.add_parser("code-digest")
    c.set_defaults(func=cmd_code_digest)
    c = sub.add_parser("smoke")
    c.add_argument("--config", required=True)
    c.add_argument("--split-dir", required=True)
    c.add_argument("--device", default="cpu")
    c.set_defaults(func=cmd_smoke)
    c = sub.add_parser("start")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--declared-sha", required=True)
    c.set_defaults(func=cmd_start)
    for name, fn in (("align", cmd_align), ("train", cmd_train), ("preflight", cmd_preflight),
                     ("validate", cmd_validate)):
        c = sub.add_parser(name)
        c.add_argument("--config", required=True)
        c.add_argument("--run", required=True)
        c.add_argument("--declared-sha", required=True)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--device", default="cuda")
        c.add_argument("--out-dir", default=f"/root/fingerspelling-l1-v3/{name}")
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
