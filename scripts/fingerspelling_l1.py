"""Instrument L1 (fingerspelling recogniser on FSboard landmarks): cache, smoke, train, validate.

    fingerspelling_l1.py cache    [--studies daun_v3 dmk_v3] [--workers 6]           R2: shards -> cache-v1 (write-once)
    fingerspelling_l1.py dry-run  --shards LOCAL.arrow... [--out FILE]                 local shards: decode, split, counts
    fingerspelling_l1.py smoke    --config C (--cache-keys K... | --local-shards P...) [--device cpu]
    fingerspelling_l1.py train    --config C --run RUN [--device cuda] [--allow-partial]
    fingerspelling_l1.py validate --config C --run RUN --declared-sha SHA [--device cuda]
    fingerspelling_l1.py start    --config C --run RUN                                   the run's start marker (write-once)
    fingerspelling_l1.py upload-log --file F --key K

Model and features: ``signtranslator/models/fingerspelling_ctc.py`` and
``signtranslator/data_engineering/fingerspelling_features.py``; data: ``signtranslator/data_engineering/fsboard.py``;
config: ``configs/fingerspelling/l1_v1.json``; rule (thresholds, DRAFT until declared):
``reports/fingerspelling_instrument_rule.md``.

**What the log carries.** Counts, steps, elapsed time and status only. Losses, error rates and per-letter figures go to
files (``metrics.jsonl``, checkpoints, ``validation.json``) uploaded write-once under
``training-runs/fingerspelling-l1-v1/runs/<run>/``. Train and dev only ever read FSboard *train* signers; FSboard test
signers are read by ``validate`` alone, which refuses to run unless the rule file is declared and its SHA-256 matches.

**Write-once.** Every R2 object is created with a conditional put; an existing object is never replaced (a different
payload under an existing key stops the job).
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


# ---- cache ----------------------------------------------------------------------------------------------------------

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


def cmd_cache(args) -> int:
    store = r2_store()
    sources = list_sources(store, args.studies)
    log(f"{len(sources)} source shards listed;", json.dumps(complete_sets([k.rsplit('/', 1)[-1] for k in sources])))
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
    signer: str
    prompt: str
    ids: list
    frames: int       # at TARGET_FPS


class Corpus:
    """Cached shards held in memory and the clips usable for CTC (filters counted, never silent)."""

    def __init__(self, payloads, splits, data_cfg: dict, stretch_max: float = 1.0):
        self.shards = [FSB.CachedShard.from_bytes(p) for p in payloads]
        self.entries: list[Entry] = []
        self.dropped = dict(split=0, too_long=0, ctc_infeasible=0, hand_scarce=0, empty_prompt=0, chars_dropped=0)
        max_frames = data_cfg.get("max_frames", 768)
        min_present = data_cfg.get("min_present_share", 0.25)
        for s, shard in enumerate(self.shards):
            for i, rec in enumerate(shard.index["clips"]):
                split = FSB.assign_split(rec["split"], rec["signer_id"])
                if split not in splits:
                    self.dropped["split"] += 1
                    continue
                ids, dropped = encode_prompt(rec["prompt"])
                self.dropped["chars_dropped"] += dropped
                if not ids:
                    self.dropped["empty_prompt"] += 1
                    continue
                frames = int(round((rec["frames"] - 1) / rec["fps"] * FF.TARGET_FPS)) + 1 if rec["fps"] > 0 else 0
                if frames * stretch_max > max_frames:
                    self.dropped["too_long"] += 1
                    continue
                if frames < ctc_min(ids):
                    self.dropped["ctc_infeasible"] += 1
                    continue
                if max(rec["left_frames"], rec["right_frames"]) < min_present * rec["frames"]:
                    self.dropped["hand_scarce"] += 1
                    continue
                self.entries.append(Entry(s, i, split, rec["signer_id"], rec["prompt"].lower(), ids, frames))

    def landmarks(self, e: Entry):
        rec, pose, left, right = self.shards[e.shard].clip(e.clip)
        return rec, pose, left, right

    def features(self, e: Entry, use_z: bool = False, rng=None, aug: dict | None = None, control: str | None = None,
                 stretch: float = 1.0) -> np.ndarray:
        rec, pose, left, right = self.landmarks(e)
        if aug is not None and rng is not None and rng.random() < aug.get("p", 1.0):
            pose, left, right, stretch = augment(pose, left, right, rec["width"], rec["height"], aug, rng)
        if control is not None:
            pose, left, right = apply_control(control, pose, left, right, rng or np.random.default_rng(0))
        x, _ = FF.features(pose, left, right, rec["width"], rec["height"], rec["fps"], stretch=stretch, use_z=use_z)
        return x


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
    t = len(pose)
    for _ in range(int(rng.integers(0, aug["hand_drop_spans"] + 1))):
        n = int(rng.integers(1, aug["hand_drop_max_frames"] + 1))
        if t > n:
            k = int(rng.integers(0, t - n))
            left[k:k + n] = np.nan
            right[k:k + n] = np.nan
    return pose, left, right, float(rng.uniform(*aug["stretch"]))


CONTROLS = ("no_hand", "still", "shuffled", "reversed")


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
        x = self.corpus.features(e, use_z=self.use_z, rng=rng, aug=self.aug)
        return x, e.ids


def collate(items):
    import torch
    lengths = [len(x) for x, _ in items]
    t = max(lengths)
    out = np.zeros((len(items), t, items[0][0].shape[1]), dtype=np.float32)
    for b, (x, _) in enumerate(items):
        out[b, :len(x)] = x
    return torch.from_numpy(out), torch.tensor(lengths), [ids for _, ids in items]


def loader(dataset, batches, workers: int):
    import torch
    return torch.utils.data.DataLoader(dataset, batch_sampler=batches, collate_fn=collate, num_workers=workers,
                                       persistent_workers=False, pin_memory=False)


# ---- model use --------------------------------------------------------------------------------------------------------

def build_model(model_cfg: dict, use_z: bool, max_frames: int):
    from signtranslator.models import fingerspelling_ctc as M
    cfg = M.CTCConfig(input_dim=FF.feature_dim(use_z), max_frames=max_frames, **model_cfg)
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


def signer_bootstrap(entries, refs, hyps, reps: int = 2000, seed: int = 0) -> dict:
    """Corpus CER and a 95% percentile interval resampling *signers* with replacement."""
    from signtranslator.models.fingerspelling_ctc import edit_distance
    by = {}
    for e, r, h in zip(entries, refs, hyps):
        d = by.setdefault(e.signer, [0, 0])
        d[0] += edit_distance(r, h)
        d[1] += len(r)
    signers = sorted(by)
    errs = np.array([by[s][0] for s in signers], dtype=float)
    lens = np.array([by[s][1] for s in signers], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(signers), size=(reps, len(signers)))
    boot = errs[draws].sum(1) / lens[draws].sum(1)
    return dict(cer=float(errs.sum() / lens.sum()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
                signers=len(signers), clips=len(refs), characters=int(lens.sum()))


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


# ---- train --------------------------------------------------------------------------------------------------------------

def load_cache(store, studies, allow_partial: bool, keys=None):
    """(payloads, manifest): every cache file of the studies (all shards of every split must be present unless
    ``allow_partial``), each with its SHA-256."""
    if keys is None:
        keys = []
        for study in studies:
            keys += [k for k in store.list(f"{FSB.FSBOARD_PREFIX}/{FSB.CACHE_VERSION}/{study}/") if k.endswith(".npz")]
    names = [k.rsplit("/", 1)[-1][:-len(".npz")] for k in keys]
    sets = complete_sets(names) if names else {}
    if not allow_partial and (not sets or not all(v["complete"] for v in sets.values())
                              or {s.split("-")[0] for s in sets} != set(studies)):
        raise SystemExit(f"ALERT the cache is incomplete: {json.dumps(sets)}")
    payloads, manifest = [], []
    for k in sorted(keys):
        b = store.get(k)
        payloads.append(b)
        manifest.append(dict(key=k, sha256=hashlib.sha256(b).hexdigest(), bytes=len(b)))
    return payloads, dict(cache=manifest, sets=sets)


def cmd_train(args) -> int:
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    cfg = load_config(args.config)
    d, tr, aug = cfg["data"], cfg["train"], cfg["augment"]
    use_z = bool(d["use_z"])
    store = r2_store() if not args.local_cache else None
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    if store is not None and store.list(run_prefix + "/"):
        raise SystemExit(f"ALERT {run_prefix} already holds objects: a run name is used once")
    t0 = time.time()
    if args.local_cache:
        files = sorted(Path(args.local_cache).glob("*.npz"))
        payloads = [f.read_bytes() for f in files]
        manifest = dict(cache=[dict(key=f.name, sha256=hashlib.sha256(b).hexdigest(), bytes=len(b))
                               for f, b in zip(files, payloads)], sets={})
    else:
        payloads, manifest = load_cache(store, d["studies"], args.allow_partial)
    log(f"cache: {len(payloads)} shards loaded in {time.time() - t0:.0f} s")
    corpus = Corpus(payloads, {"train", "dev"}, d, stretch_max=aug["stretch"][1])
    del payloads
    train = [e for e in corpus.entries if e.split == "train"]
    dev = [e for e in corpus.entries if e.split == "dev"]
    signer_sets = FSB.check_signer_disjoint(
        [dict(signer_id=e.signer, split="train", split_used=e.split) for e in corpus.entries])
    if not signer_sets["disjoint"]:
        raise SystemExit("ALERT train and dev share a signer")
    manifest.update(config=cfg, config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                    clips=dict(train=len(train), dev=len(dev)), signers=signer_sets["signers"], dropped=corpus.dropped,
                    git=git_commit(), torch=torch.__version__, run=args.run)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    log(f"clips train {len(train)} dev {len(dev)}; signers {json.dumps(signer_sets['signers'])}; dropped {json.dumps(corpus.dropped)}")
    if store is not None:
        put_or_fail(store, f"{run_prefix}/manifest.json", (out / "manifest.json").read_bytes())

    torch.manual_seed(tr["seed"])
    device = args.device
    model = build_model(cfg["model"], use_z, d["max_frames"]).to(device)
    mean, std = fit_normaliser(corpus, train, use_z, 3000, tr["seed"])
    model.set_normaliser(mean, std)
    log(f"model parameters {M.parameter_count(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"], betas=(0.9, 0.98))
    rng = np.random.default_rng(tr["seed"])
    data = ClipDataset(corpus, train, use_z, aug, tr["seed"])
    lengths = [int(e.frames * aug["stretch"][1]) + 1 for e in train]
    per_epoch = len(make_batches(lengths, tr["frames_per_batch"], np.random.default_rng(0)))
    total = per_epoch * tr["epochs"]
    budget = tr["budget_hours"] * 3600
    started = time.time()
    step, best, history = 0, None, []
    amp = device.startswith("cuda")
    for epoch in range(tr["epochs"]):
        data.epoch = epoch
        batches = make_batches(lengths, tr["frames_per_batch"], rng)
        model.train()
        frames = 0
        for x, lens, ids in loader(data, batches, tr["workers"]):
            for g in opt.param_groups:
                g["lr"] = M.cosine_lr(step, total, tr["warmup_steps"], tr["lr"])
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
                history.append(dict(step=step, epoch=epoch, loss=float(loss.detach())))
            if time.time() - started > budget:
                break
        spent = time.time() - started
        log(f"epoch {epoch + 1}/{tr['epochs']} steps {step} elapsed {spent:.0f} s frames/s {frames / max(1e-9, spent / (epoch + 1)):.0f}")
        last = time.time() - started > budget or epoch + 1 == tr["epochs"]
        if (epoch + 1) % tr["eval_every_epochs"] == 0 or last:
            hyps = read(model, corpus, dev, use_z, device)
            refs = [e.prompt for e in dev]
            dev_cer = M.cer(refs, hyps)
            history.append(dict(step=step, epoch=epoch, dev_cer=dev_cer, elapsed=spent))
            ckpt = dict(model=model.state_dict(), config=model.config.to_dict(), use_z=use_z, epoch=epoch, step=step,
                        dev_cer=dev_cer, run=args.run, manifest_sha256=hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())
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
    summary = dict(run=args.run, best_epoch=best[1] if best else None, steps=step, elapsed=time.time() - started)
    (out / "best.json").write_text(json.dumps(summary, indent=1))
    if store is not None:
        put_or_fail(store, f"{run_prefix}/metrics.jsonl", (out / "metrics.jsonl").read_bytes())
        put_or_fail(store, f"{run_prefix}/best.json", (out / "best.json").read_bytes())
    log(f"train done: {step} steps, best checkpoint epoch {summary['best_epoch']}")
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
    model = build_model(sm["model"], use_z, d["max_frames"]).to(args.device)
    mean, std = fit_normaliser(corpus, entries, use_z, len(entries), 0)
    model.set_normaliser(mean, std)
    opt = torch.optim.AdamW(model.parameters(), lr=sm["lr"])
    data = ClipDataset(corpus, entries, use_z, None, 0)
    items = [data[k] for k in range(len(data))]
    losses = []
    for step in range(sm["steps"]):
        model.train()
        x, lens, ids = collate(items)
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

def declared_rule_sha(path: Path = RULE_FILE) -> str:
    text = path.read_text()
    if "Status: DECLARED" not in text:
        raise SystemExit("ALERT the instrument rule is not declared (still a draft): no test signer is read")
    return hashlib.sha256(path.read_bytes()).hexdigest()


# The thresholds of reports/fingerspelling_instrument_rule.md section 3 (DRAFT): G5 (cross domain) and G6 (renders) are
# evaluated by their own commands; G7 is the test suite.
GATES = dict(g1_letters_hi=0.25, g2_min_count=50, g2_min_recall=0.80, g2_min_precision=0.80, g2_min_graded=20,
             g3a_max_letters=0.5, g3a_min_cer=0.95, g3b_min_cer=0.85, g3c_min_cer=0.80, g3c_chance_margin=0.10,
             g4_max_rise=0.10)


def gates(result: dict, g: dict = GATES) -> dict:
    """Pass/fail of G1-G4 from a validation result (section 3 of the rule)."""
    graded = sorted(c for c, v in result["per_letter"].items()
                    if v["count"] >= g["g2_min_count"] and (v["recall"] or 0.) >= g["g2_min_recall"]
                    and (v["precision"] or 0.) >= g["g2_min_precision"])
    c = result["controls"]
    out = dict(
        G1=result["letters_only"]["hi"] <= g["g1_letters_hi"],
        G2=len(graded) >= g["g2_min_graded"],
        G3a=c["no_hand"]["letters_per_clip"] <= g["g3a_max_letters"] and c["no_hand"]["cer"] >= g["g3a_min_cer"],
        G3b=c["still"]["cer"] >= g["g3b_min_cer"],
        G3c=c["shuffled"]["cer"] >= g["g3c_min_cer"] and c["shuffled"]["cer"] >= result["chance_cer"] - g["g3c_chance_margin"],
        G4=result["slow_2_4"]["cer"] <= result["slow_2_4"]["cer_unstretched_same_clips"] + g["g4_max_rise"])
    return dict(passed=out, all_passed=all(out.values()), graded_letters=graded)


def cmd_validate(args) -> int:
    """In-domain held-out-signer CER, per-letter reliability, controls and the slow-rate check on FSboard test signers,
    as the declared rule defines them. Writes validation.json (figures) and uploads it write-once."""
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
    payloads, manifest = load_cache(store, d["studies"], allow_partial=False)
    corpus = Corpus(payloads, {"test"}, d)
    test = corpus.entries
    refs = [e.prompt for e in test]
    hyps = read(model, corpus, test, use_z, args.device)
    result = dict(run=args.run, epoch=best["best_epoch"], rule_sha256=args.declared_sha, dropped=corpus.dropped,
                  in_domain=signer_bootstrap(test, refs, hyps), chance_cer=chance_cer(refs, hyps))
    letters_only = [("".join(c for c in r if c in M.LETTERS), "".join(c for c in h if c in M.LETTERS)) for r, h in zip(refs, hyps)]
    keep = [k for k, (r, _) in enumerate(letters_only) if r]
    result["letters_only"] = signer_bootstrap([test[k] for k in keep], [letters_only[k][0] for k in keep],
                                              [letters_only[k][1] for k in keep])
    result["per_letter"] = M.per_char(refs, hyps)
    result["controls"] = {}
    for c in CONTROLS:
        h = read(model, corpus, test, use_z, args.device, control=c)
        result["controls"][c] = dict(cer=M.cer(refs, h), letters_per_clip=float(np.mean([sum(ch in M.LETTERS for ch in x) for x in h])))
    rates = [sum(ch.isalpha() for ch in e.prompt) / (e.frames / FF.TARGET_FPS) for e in test]
    stretch = [max(1.0, r / 2.4) for r in rates]
    sel = [k for k, e in enumerate(test) if e.frames * stretch[k] <= model.config.max_frames]
    h = read(model, corpus, [test[k] for k in sel], use_z, args.device, stretch=[stretch[k] for k in sel])
    result["slow_2_4"] = dict(clips=len(sel), cer=M.cer([refs[k] for k in sel], h),
                              cer_unstretched_same_clips=M.cer([refs[k] for k in sel], [hyps[k] for k in sel]))
    result["gates"] = gates(result)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    put_or_fail(store, f"{run_prefix}/validation/validation.json", (out / "validation.json").read_bytes())
    log(f"validate done: {len(test)} test clips read; validation.json stored")
    return 0


# ---- dry run ------------------------------------------------------------------------------------------------------------

def cmd_dry_run(args) -> int:
    """Decode local shards: counts per split, signer disjointness, canonicalisation decisions, feature shapes. No prompt
    text is written."""
    records, decisions = [], {}
    t0 = time.time()
    for p in args.shards:
        for c in FSB.iter_shard(p, limit=args.limit):
            r = c.record()
            r["split_used"] = FSB.assign_split(c.split, c.signer_id)
            records.append(r)
            x, info = FF.features(c.pose, c.left, c.right, c.width, c.height, c.fps)
            if not np.isfinite(x).all() or x.shape[1] != FF.FEATURE_DIM:
                raise SystemExit(f"ALERT bad features for clip {c.clip_id}")
            key = f"slot={info['slot']} mirrored={info['mirrored']}"
            decisions[key] = decisions.get(key, 0) + 1
    by_split = {}
    for r in records:
        by_split.setdefault(r["split_used"], []).append(r)
    from signtranslator.models.fingerspelling_ctc import encode
    dropped_chars = sum(encode(r["prompt"])[1] for r in records)
    summary = dict(shards=[Path(p).name for p in args.shards], seconds=round(time.time() - t0, 1),
                   splits={k: FSB.summarise(v) for k, v in sorted(by_split.items())},
                   disjoint=FSB.check_signer_disjoint(records), canonical_decisions=decisions,
                   feature_dim=FF.FEATURE_DIM, characters_outside_charset=dropped_chars)
    text = json.dumps(summary, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


def cmd_start(args) -> int:
    """The run's start marker, write-once, before any training step: commit, config SHA-256, time, smoke status."""
    store = r2_store()
    payload = json.dumps(dict(run=args.run, git=git_commit(), config=str(args.config),
                              config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                              started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), smoke="ok"),
                         indent=1, sort_keys=True).encode()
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
    c = sub.add_parser("cache")
    c.add_argument("--studies", nargs="+", default=list(FSB.STUDIES))
    c.add_argument("--workers", type=int, default=6)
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
    c.add_argument("--local-cache", help="a directory of cache .npz files (tests; nothing is uploaded)")
    c.set_defaults(func=cmd_train)
    c = sub.add_parser("validate")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--declared-sha", required=True)
    c.add_argument("--device", default="cuda")
    c.add_argument("--out-dir", default="/root/fingerspelling-l1/validate")
    c.set_defaults(func=cmd_validate)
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
