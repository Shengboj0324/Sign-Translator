"""S2b of the DailyMoth news word bank: Tier B recurrence spotting and the joint disjoint assignment
(``reports/research/dm_news_word_bank.md`` section 3, S2b; ``reports/dm_news_bank_build.md``). The pure core is
``signtranslator.generation.dm_bank``; this script feeds it from the store.

Reads only S1's outputs under ``dm_bank_source.BANK_PREFIX/s1/`` and the filtered prefix's ``train_allowed.tsv`` (captions), through
``dm_bank_source.BankStore`` (``GuardedFetch``). No reader, recogniser, back-translator or other instrument is imported
(``FORBIDDEN_MODULES``; ``tests/test_dm_bank.py`` checks the import closure). Tier A spans (v3d, S2a) enter only as a plain JSONL file.

Subcommands:
- ``features --shard k --shards N``: per episode, every converted S1 item resampled to 24 fps: the three feature groups
  (``dm_bank.frame_features`` with the corpus's dominant side, ``corpus_dominant``), z-scored with the episode's
  own statistics (``episode_stats``, ``normalise``), and the per-frame physical flags (``dm_bank.physical_flags``; elbows inside the image
  from the stored raw landmarks). One ``features/<episode>.npz`` (float16) and ``.json`` (items, frames, offsets) per episode.
- ``lemmas``: every clip's bankable lemmas (``dm_bank.caption_lemmas``), the bank-dev / bank-train split
  (``dm_bank_source.bank_split``, pinned ``BANK_DEV_WEEKS_SHA256``) and, per split, the lemmas in at least ``K`` captions of that split.
  ``lemmas.json``.
- ``spot --split S --shard k --shards N``: every lemma of split S in the shard (lemma k belongs to shard k mod N): positives and negatives
  of that split only (``pick_positives``, ``pick_negatives``), ``dm_bank.spot`` (prototype from a selection half, AUC and consistency
  from the held-out half). Guest and interview clips are left out (``OTHER_PERSON_MAX``). On bank-dev ``--null M`` adds M null
  pseudo-lemmas **per positive-count band**, size-matched to the band's real lemmas (``null_sets``; the threshold fit's null). ``spot-<S>/<k>-of-<N>.jsonl``.
- ``assign --split bank-train [--tier-a FILE]``: per clip, every lemma's accepted instance (Tier B) and Tier A's spans, assigned jointly
  (``dm_bank.assign_joint``). ``assign-bank-train.jsonl``.

Everything is write-once under ``BANK_PREFIX/s2/``; a finished shard is skipped.

    python scripts/dm_bank_spot.py features --store r2 --shard 0 --shards 1 --workers 28
    python scripts/dm_bank_spot.py lemmas --store r2
    python scripts/dm_bank_spot.py spot --store r2 --split bank-dev --null 40 --shard 0 --shards 1 --workers 28
    python scripts/dm_bank_spot.py spot --store r2 --split bank-train --shard 0 --shards 2 --workers 28
    python scripts/dm_bank_spot.py assign --store r2 --split bank-train [--tier-a tier_a.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data import dm_bank_source as S  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402

STAGE = "s2"
S1 = "s1"
K = 5
LEMMAS_KEY = f"{S.BANK_PREFIX}/{STAGE}/lemmas.json"
FORBIDDEN_MODULES = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
                     "bt_corpora", "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation",
                     "score_generated_retrieval", "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer",
                     "transformers", "fingerspelling_grader", "fs_grader")
PHYS_BOOL = ("hand_Left", "hand_Right", "forearm_Left", "forearm_Right", "elbow_Left", "elbow_Right", "index_extended")
PHYS_FLOAT = ("speed_Left", "speed_Right", "finger_speed")


def features_key(episode: str, suffix: str) -> str:
    D.assert_names_training_safe([f"dailymoth-70h/raw_videos/{episode}.mp4"])
    return f"{S.BANK_PREFIX}/{STAGE}/features/{episode}{suffix}"


# ---- features -----------------------------------------------------------------------------------------------------------------------

def elbow_flags_at(clip, times24: np.ndarray) -> dict:
    """Side -> (T24,) elbow inside the image, at the native frame nearest each 24 fps timestamp."""
    from signtranslator.data_engineering.video_landmarks import elbows_in_image
    inside = elbows_in_image(clip.pose_image)
    found = np.asarray(clip.pose_found, dtype=bool)
    t = np.asarray(clip.times)
    j = np.clip(np.searchsorted(t, times24), 0, len(t) - 1)
    j0 = np.clip(j - 1, 0, len(t) - 1)
    near = np.where(np.abs(t[j0] - times24) < np.abs(t[j] - times24), j0, j)
    return {s: inside[s][near] & found[near] for s in inside}


def corpus_dominant(done: dict) -> str:
    """The bank's dominant side, one for the whole corpus (one host): the side with the longer total image-plane wrist path over every
    converted S1 item (``DONE.json``'s ``wrist_image_path_total``; per clip the side flips with the content, 9 to 11 in the smoke)."""
    tot = done["wrist_image_path_total"]
    return "Left" if tot["Left"] > tot["Right"] else "Right"


def item_raw(it: dict, loaders, dominant: str) -> dict:
    """One item's un-normalised feature groups and physical flags at 24 fps (the per-item half of ``episode_features``)."""
    load_state, load_landmarks = loaders
    st = B.at_rate(load_state(it))
    f = B.frame_features(st, dominant)
    lm = load_landmarks(it)
    p = B.physical_flags(st, dominant=dominant, elbow_in_image=elbow_flags_at(lm, np.asarray(st.timestamps)))
    phys = {}
    for side in ("Left", "Right"):
        phys[f"hand_{side}"], phys[f"forearm_{side}"] = p.hand[side], p.forearm[side]
        phys[f"elbow_{side}"], phys[f"speed_{side}"] = p.elbow_in_image[side], p.wrist_speed[side]
    phys["finger_speed"], phys["index_extended"] = p.finger_speed, p.index_extended
    return dict(raw=f, phys=phys, frames=int(len(st.timestamps)))


def assemble_episode(items: list[dict], raws: list[dict], dominant: str) -> tuple[bytes, dict]:
    """(npz bytes, index) of one episode from its items' ``item_raw`` results: per-episode statistics, then each item normalised."""
    if dominant not in ("Left", "Right"):
        raise ValueError("dominant: Left or Right")
    votes = collections.Counter(i["tracking"]["dominant"] for i in items if i["tracking"].get("dominant"))
    stats = B.episode_stats([r["raw"] for r in raws])
    feats, phys, index, offset = [], {k: [] for k in PHYS_BOOL + PHYS_FLOAT}, [], 0
    for it, r in zip(items, raws):
        x = B.normalise(r["raw"], stats)
        for k in PHYS_BOOL + PHYS_FLOAT:
            phys[k].append(r["phys"][k])
        feats.append(x)
        index.append(dict(item=it["item"], clip=it["clip"], kind=it["kind"], frames=int(len(x)), offset=offset,
                          state_key=it["state_key"], state_sha256=it["state_sha256"],
                          other_person=(it.get("tracking") or {}).get("other_person")))
        offset += len(x)
    arrays = dict(features=np.concatenate(feats).astype(np.float16) if feats else np.zeros((0, 1), np.float16))
    for k in PHYS_BOOL:
        arrays[k] = np.concatenate(phys[k]).astype(bool) if feats else np.zeros(0, bool)
    for k in PHYS_FLOAT:
        arrays[k] = np.concatenate(phys[k]).astype(np.float16) if feats else np.zeros(0, np.float16)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue(), dict(dominant=dominant, votes=dict(votes), items=index, width=int(arrays["features"].shape[1]),
                                feature_set=B.FEATURE_SET,
                                stats={g: [np.asarray(m).round(6).tolist(), np.asarray(sd).round(6).tolist()] for g, (m, sd) in stats.items()})


def episode_features(items: list[dict], loaders, dominant: str) -> tuple[bytes, dict]:
    """(npz bytes, index) for one episode's converted items, sequentially. ``loaders``: (load_state(item) -> state, load_landmarks(item)
    -> ClipLandmarks). ``dominant``: the corpus's (``corpus_dominant``)."""
    if dominant not in ("Left", "Right"):
        raise ValueError("dominant: Left or Right")
    return assemble_episode(items, [item_raw(it, loaders, dominant) for it in items], dominant)


def load_episode(store, episode: str) -> tuple[dict, dict]:
    """(arrays, index) of an episode's features file, checked against the index's SHA-256."""
    index = json.loads(store.get(features_key(episode, ".json")))
    raw = store.get(features_key(episode, ".npz"))
    if hashlib.sha256(raw).hexdigest() != index["npz_sha256"]:
        raise SystemExit(f"{episode}: features file differs from its index")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, index


def s1_reports(store, plan: dict, episode: str) -> list[dict]:
    out = []
    for item in plan["items"][episode]:
        rk = S.derived_key(S1, "reports", item["item"], ".json")
        if store.exists(rk):
            r = json.loads(store.get(rk))
            if r.get("status") == "converted":
                out.append(r)
    return out


def store_loaders(store):
    """(load_state, load_landmarks) reading S1's outputs, each checked against the report's SHA-256."""
    from signtranslator.data_engineering.video_landmarks import load_raw_landmarks
    from signtranslator.pose.multichannel import MultichannelMotion
    import tempfile

    def load_state(it):
        raw = store.get(it["state_key"])
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "s.npz").write_bytes(raw)
            return MultichannelMotion.load(Path(t) / "s.npz", expected_sha256=it["state_sha256"])

    def load_landmarks(it):
        return load_raw_landmarks(store.get(it["landmarks_key"]), expected_sha256=it["landmarks_sha256"])
    return load_state, load_landmarks


def features_episode(store, plan: dict, episode: str, dominant: str) -> dict:
    """One episode, sequentially (tests and small runs; the pod uses ``features_main``'s shared item queue)."""
    if store.exists(features_key(episode, ".json")):
        return dict(episode=episode, resumed=True)
    items = s1_reports(store, plan, episode)
    payload, index = episode_features(items, store_loaders(store), dominant)
    return write_episode(store, episode, payload, index)


def write_episode(store, episode: str, payload: bytes, index: dict) -> dict:
    index.update(episode=episode, npz_sha256=hashlib.sha256(payload).hexdigest())
    store.put(features_key(episode, ".npz"), payload)
    store.put(features_key(episode, ".json"), S.json_bytes(index))
    return dict(episode=episode, items=len(index["items"]), frames=sum(i["frames"] for i in index["items"]))


# ---- lemmas and splits --------------------------------------------------------------------------------------------------------------

def lemma_plan(rows: list[S.ClipRow], lexicon: dict, *, pinned: str | None = S.BANK_DEV_WEEKS_SHA256) -> dict:
    """The clips' lemma sets, the split and each split's bankable lemmas (``K`` captions or more in that split)."""
    split = S.bank_split({r.episode for r in rows}, pinned=pinned)
    dev = set(split["bank-dev"])
    clips, surface = {}, {}
    for r in rows:
        lm, sf = B.caption_lemmas(r.caption, lexicon)
        for t, x in sf.items():
            surface.setdefault(t, x)
        clips[r.stem] = dict(episode=r.episode, split="bank-dev" if r.episode in dev else "bank-train", lemmas=sorted(lm))
    per = {}
    for name in S.SPLITS:
        per[name] = B.bankable([c for c in clips.values() if c["split"] == name], K)
    return dict(kind="dm-news-bank-lemmas", k=K, weeks_sha256=pinned, clips=clips, bankable=per,
                surface={t: x for t, x in sorted(surface.items()) if not B.never_bankable(x)},
                counts={n: dict(clips=sum(c["split"] == n for c in clips.values()), episodes=len(split[n]), lemmas=len(per[n]))
                        for n in S.SPLITS})


# ---- spotting --------------------------------------------------------------------------------------------------------------------------

_SHARED: dict = {}


#: review N10: a clip whose frames show a second person (at least half the signer's size, S1's ``other_person``) on more than this share is
#: a guest or interview shot and is left out of positives and negatives alike
OTHER_PERSON_MAX = .1


def load_split(store, lemmas: dict, split: str) -> dict:
    """Every clip of ``split`` with features: {feats: [(T, D) float16], clips: [{name, item, episode, lemmas, frames}]}. Refuses any clip of
    another split (and so every evaluation episode, which is in none); leaves out guest and interview clips (``OTHER_PERSON_MAX``)."""
    eps = sorted({c["episode"] for c in lemmas["clips"].values() if c["split"] == split})
    weeks = S.bank_dev_weeks({c["episode"] for c in lemmas["clips"].values()}, pinned=lemmas["weeks_sha256"])
    S.assert_split(eps, split, weeks)
    feats, clips, guests = [], [], 0
    for ep in eps:
        arrays, index = load_episode(store, ep)
        if index.get("episode", ep) != ep:
            raise SystemExit(f"{ep}: its features index names another episode")
        for it in index["items"]:
            stem = it["clip"].rsplit(".", 1)[0]
            meta = lemmas["clips"].get(stem)
            if meta is None or meta["split"] != split or meta["episode"] != ep:
                raise SystemExit(f"{it['item']}: not a clip of {split}")
            if (it.get("other_person") or 0.) > OTHER_PERSON_MAX:
                guests += 1
                continue
            feats.append(arrays["features"][it["offset"]:it["offset"] + it["frames"]])
            clips.append(dict(name=stem, item=it["item"], episode=ep, lemmas=frozenset(meta["lemmas"]), frames=it["frames"]))
    S.assert_split(sorted({c["episode"] for c in clips}), split, weeks)
    return dict(feats=feats, clips=clips, episodes=eps, guests_left_out=guests)


def null_sets(clips: list[dict], sizes: dict, per_band: int, *, salt: str = "dm-news-bank-v1|null") -> list[dict]:
    """Size-matched null pseudo-lemmas (review B1): for each positive-count band holding real lemmas, ``per_band`` sets of random clips
    (keyed hash) whose sizes cycle through that band's real positive counts (``sizes``: {band: [counts]}), each from at least 3 episodes.
    Their positives share no word by construction; they set the per-band bounds."""
    out, k = [], 0
    for band in sorted(sizes):
        counts = sorted(sizes[band])
        if not counts:
            continue
        made = 0
        while made < per_band and k < 100 * per_band * max(len(sizes), 1):
            size = counts[made % len(counts)]
            order = sorted(range(len(clips)), key=lambda i: hashlib.sha256(f"{salt}|{k}|{clips[i]['name']}".encode()).hexdigest())
            pick = order[:size]
            k += 1
            if len({clips[i]["episode"] for i in pick}) >= B.MIN_EPISODES:
                out.append(dict(lemma=f"null:{band}:{made}", positives=pick))
                made += 1
    return out


def real_sizes(clips: list[dict], words) -> dict:
    """{band: [positive counts]} of the real lemmas (``pick_positives``) of a split."""
    out: dict = {}
    for w in words:
        n = len(B.pick_positives(clips, w))
        band = B.band_of(n)
        if band:
            out.setdefault(band, []).append(n)
    return out


def spot_one(task) -> dict:
    """One lemma (or null pseudo-lemma) on the shared split (``_SHARED``, inherited by fork)."""
    lemma, given = task
    data = _SHARED["data"]
    clips, feats = data["clips"], data["feats"]
    if given is None:
        pos = B.pick_positives(clips, lemma)
    else:
        pos = [clips[i] for i in given]
    if len(pos) < 2:
        return dict(lemma=lemma, status="too_few_positives", positives=len(pos))
    marker = lemma if given is None else f"\x00{lemma}"                  # a null set's negatives: every clip outside it
    if given is not None:
        chosen = {c["name"] for c in pos}
        pool = [dict(c, lemmas=c["lemmas"] | ({marker} if c["name"] in chosen else set())) for c in clips]
        neg = B.pick_negatives(pool, marker, pos)
    else:
        neg = B.pick_negatives(clips, lemma, pos)
    name_to = {c["name"]: i for i, c in enumerate(clips)}
    P = [name_to[c["name"]] for c in pos]
    N = [name_to[c["name"]] for c in neg]
    t = time.monotonic()
    r = B.spot(_F32(feats), P, N, _SHARED["params"], key=lemma)
    if r is None:
        return dict(lemma=lemma, status="unscored")
    def ref(i):
        return dict(clip=clips[i]["name"], item=clips[i]["item"], episode=clips[i]["episode"])
    import dm_bank_extract as X
    return dict(lemma=lemma, status="spotted", null=given is not None, seconds=round(time.monotonic() - t, 2), _peak_rss=X.peak_rss_bytes(),
                prototype=dict(ref(r["prototype"]["clip"]), lo=r["prototype"]["lo"], hi=r["prototype"]["hi"]),
                auc=r["auc"], consistency=r["consistency"], consistency_raw=r["consistency_raw"], threshold=r["threshold"],
                positives=[clips[i]["name"] for i in P], held_out=[clips[i]["name"] for i in r["held_out"]["positives"]],
                matches=[dict(ref(i), distance=d, lo=lo, hi=hi, positive=i in set(P), accepted=i in set(r["accepted"]))
                         for i, (d, lo, hi) in sorted(r["matches"].items())])


class _F32:
    """Lazy float32 view of the shared float16 features (no copy of the whole split per lemma)."""

    def __init__(self, feats):
        self._f = feats

    def __getitem__(self, i):
        return self._f[i].astype(np.float32)

    def __len__(self):
        return len(self._f)


def _init_shared(data, params):
    _SHARED["data"], _SHARED["params"] = data, params


def spot_shard(store, lemmas: dict, split: str, shard: int, shards: int, *, workers: int, null: int = 0, smoke: int = 0,
               check_memory_for: int = 0, log=print) -> dict:
    """One shard of ``split`` (module docstring). ``smoke`` > 0: only the shard's first ``smoke`` lemmas and null sets, timed, nothing
    written; with ``check_memory_for`` it fails when the workers' peak RSS x that many workers exceeds 85% of the memory limit. Keys
    starting with ``_`` (the workers' peak RSS) never reach the stored results."""
    if null and split != "bank-dev":
        raise SystemExit("null pseudo-lemmas are the threshold fit's: bank-dev only")
    key = f"{S.BANK_PREFIX}/{STAGE}/spot-{split}/{shard:03d}-of-{shards:03d}.jsonl"
    if not smoke and store.exists(key):
        log(f"{key} exists: nothing to do")
        return dict(resumed=True)
    data = load_split(store, lemmas, split)
    words = sorted(lemmas["bankable"][split])
    tasks = [(w, None) for k, w in enumerate(words) if k % shards == shard]
    if null:
        nulls = null_sets(data["clips"], real_sizes(data["clips"], words), null)
        tasks += [(n["lemma"], n["positives"]) for k, n in enumerate(nulls) if k % shards == shard]
    if smoke:
        tasks = tasks[:smoke] + [t for t in tasks if t[1] is not None][:max(1, smoke // 4)] if null else tasks[:smoke]
    params = B.SpotParams()
    _init_shared(data, params)
    t0 = time.monotonic()
    out = []
    ctx = multiprocessing.get_context("fork") if workers > 1 else None
    if ctx is None:
        it = map(spot_one, tasks)
        pool = None
    else:
        pool = ctx.Pool(workers)
        it = pool.imap(spot_one, tasks, chunksize=1)
    try:
        for k, r in enumerate(it):
            out.append(r)
            if (k + 1) % 50 == 0:
                log(f"S2b {split} shard {shard}: {k + 1}/{len(tasks)} ({time.monotonic() - t0:.0f} s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    peak = max([int(r.get("_peak_rss") or 0) for r in out] + [0])
    out = [{k: v for k, v in r.items() if not k.startswith("_")} for r in out]
    if smoke:
        import dm_bank_extract as X
        secs = [r["seconds"] for r in out if r.get("seconds") is not None]
        limit = X.memory_limit_bytes()
        fails = X.memory_verdict(peak, check_memory_for, limit) if check_memory_for else []
        log(f"S2B-SMOKE-DONE {split} {dict(collections.Counter(r['status'] for r in out))} median {np.median(secs) if secs else None} s per "
            f"lemma ({time.monotonic() - t0:.0f} s wall); peak worker RSS {peak / 2**30:.2f} GiB x {check_memory_for or workers} vs limit "
            f"{(limit or 0) / 2**30:.1f} GiB: {'OK' if not fails else '; '.join(fails)}", flush=True)
        if fails:
            raise SystemExit("ALERT S2b smoke memory check failed: " + "; ".join(fails))
        return dict(smoke=len(out), peak_rss=peak)
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in out).encode()
    store.put(key, body)
    counts = collections.Counter(r["status"] for r in out)
    log(f"S2B-SHARD-DONE {split} {shard}/{shards} {dict(counts)} params {json.dumps(params.to_dict())}", flush=True)
    return dict(counts)


# ---- the joint assignment ----------------------------------------------------------------------------------------------------------

def read_tier_a(path: str | None = None, *, body: bytes | None = None) -> dict:
    """{clip stem: [Span]} from Tier A's JSONL (``dm_tier_a.tier_a_record``: clip, word, lo, hi, value, occurrence; frames at 24 fps), from a
    local file or from bytes: plain records, no model."""
    out: dict = collections.defaultdict(list)
    if body is None:
        if not path:
            return out
        body = Path(path).read_bytes()
    for line in body.decode().splitlines():
        if line.strip():
            r = json.loads(line)
            D.assert_names_training_safe([r["clip"] if r["clip"].endswith(".mp4") else r["clip"] + ".mp4"])
            stem = r["clip"][:-4] if r["clip"].endswith(".mp4") else r["clip"]          # stems hold dots (2021.1.4): strip only .mp4
            out[stem].append(B.Span(r["word"], "A", int(r["lo"]), int(r["hi"]), float(r["value"]),
                                                          int(r.get("occurrence") or 0)))
    return out


def assign_clips(results: list[dict], tier_a: dict, *, weeks: frozenset | None = None, items_a: dict | None = None) -> tuple[list[dict], dict]:
    """Per clip, the accepted Tier B instances of every (real) lemma and Tier A's spans, assigned jointly. Returns the chosen instances
    ({lemma, tier, clip, item, episode, lo, hi, distance}) and counts."""
    items_a = items_a or {}
    by_clip: dict = collections.defaultdict(list)
    meta: dict = {}
    for r in results:
        if r.get("status") != "spotted" or r.get("null"):
            continue
        for m in r["matches"]:
            if m["positive"] and m["accepted"]:
                by_clip[m["clip"]].append(B.Span(r["lemma"], "B", m["lo"], m["hi"], B.tier_b_value(m["distance"], r["threshold"])))
                meta[(m["clip"], r["lemma"])] = m
    out, counts = [], collections.Counter()
    for clip in sorted(set(by_clip) | set(tier_a)):
        first = [s for s in tier_a.get(clip, []) if s.occurrence == 0]
        chosen, method = B.assign_joint(by_clip.get(clip, []) + first)
        chosen = B.add_repeats(chosen, [s for s in tier_a.get(clip, []) if s.occurrence > 0])
        counts[method] += 1
        offered = len(by_clip.get(clip, [])) + len(tier_a.get(clip, []))
        counts["dropped"] += offered - len(chosen)
        for s in chosen:
            m = meta.get((clip, s.word)) if s.tier == "B" else None
            out.append(dict(lemma=s.word, tier=s.tier, clip=clip, lo=s.lo, hi=s.hi, value=s.value, occurrence=s.occurrence,
                            item=m["item"] if m else items_a.get(clip), episode=m["episode"] if m else D.episode_of(clip + ".mp4"),
                            distance=m["distance"] if m else None))
    if weeks is not None:                                   # the bank is assigned on bank-train only (review N9)
        S.assert_split(sorted({o["episode"] for o in out}), "bank-train", weeks)
    counts["instances"] = len(out)
    counts["tier_a"] = sum(o["tier"] == "A" for o in out)
    return out, dict(counts)


# ---- commands ------------------------------------------------------------------------------------------------------------------------

def open_store(spec: str) -> S.BankStore:
    from signtranslator.data.dm_bank_source import make_store
    return S.BankStore(make_store(spec))


def s1_plan(store, sha: str) -> dict:
    import dm_bank_extract as X
    return X.load_plan(store, sha)


#: items per task of the features queue (review 2026-12-31: one task per episode left most workers idle in S1)
FEATURE_CHUNK = 8


def episode_rows(plan: dict, episode: str, rows: list) -> tuple[list[dict], list[dict]]:
    """(reports, item_raw results) of one episode's chunks, which arrive in any order, restored to the plan's item order."""
    order = {i["item"]: k for k, i in enumerate(plan["items"][episode])}
    rows = sorted(rows, key=lambda r: order[r[0]["item"]])
    return [r for r, _ in rows], [x for _, x in rows]


def features_main(a) -> int:
    """Every converted S1 item of the shard through one shared queue of item chunks (``FEATURE_CHUNK``); the parent collects each episode's
    items as they come back and writes the episode (per-episode statistics need all of them) as soon as its last chunk is in."""
    store = open_store(a.store)
    plan = s1_plan(store, a.plan_sha256)
    if not store.exists(f"{S.BANK_PREFIX}/{S1}/DONE.json"):
        raise SystemExit("S1 has not finished (no DONE.json)")
    dominant = corpus_dominant(json.loads(store.get(f"{S.BANK_PREFIX}/{S1}/DONE.json")))
    eps = [e for k, e in enumerate(plan["episodes"]) if k % a.shards == a.shard and not store.exists(features_key(e, ".json"))]
    tasks = [(e, [i["item"] for i in plan["items"][e][k:k + FEATURE_CHUNK]]) for e in eps
             for k in range(0, len(plan["items"][e]), FEATURE_CHUNK)]
    left = collections.Counter(e for e, _ in tasks)
    got: dict = collections.defaultdict(list)
    import dm_bank_extract as X
    print(f"corpus dominant side: {dominant}; machine {json.dumps(X.cpu_report(a.workers))}; {len(tasks)} tasks over {len(eps)} episodes",
          flush=True)
    t0, done, peak = time.monotonic(), 0, 0
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=a.workers, initializer=X.init_worker) as pool:
        futures = {pool.submit(_features_worker, (e, names, a.plan_sha256, a.store, dominant)): e for e, names in tasks}
        for fut in as_completed(futures):                  # chunks come back in any order: an episode is written when its last is in
            ep, res = futures[fut], fut.result()
            out, peak = res["rows"], max(peak, res["peak_rss"])
            got[ep] += out
            left[ep] -= 1
            if left[ep] == 0:
                payload, index = assemble_episode(*episode_rows(plan, ep, got.pop(ep)), dominant)
                out_ep = write_episode(store, ep, payload, index)
                done += 1
                print(f"features {done}/{len(eps)} episodes {json.dumps(out_ep)} ({time.monotonic() - t0:.0f} s)", flush=True)
    limit = X.memory_limit_bytes()
    n = a.check_memory_for or a.workers
    fails = X.memory_verdict(peak, n, limit)
    print(f"S2B-FEATURES-DONE peak worker RSS {peak / 2**30:.2f} GiB x {n} workers vs limit {(limit or 0) / 2**30:.1f} GiB: "
          f"{'OK' if not fails else '; '.join(fails)}", flush=True)
    if fails and a.check_memory_for:
        raise SystemExit("ALERT S2 features memory check failed: " + "; ".join(fails))
    return 0


_W: dict = {}


def _features_worker(args) -> dict:
    """One chunk of an episode's items: {rows: [(S1 report, ``item_raw``)] of its converted items, peak_rss}."""
    episode, names, sha, spec, dominant = args
    if "s" not in _W:
        _W["s"] = open_store(spec)
        _W["plan"] = s1_plan(_W["s"], sha)
        _W["loaders"] = store_loaders(_W["s"])
    store, out = _W["s"], []
    for name in names:
        r = json.loads(store.get(S.derived_key(S1, "reports", name, ".json")))
        if r.get("status") == "converted":
            out.append((r, item_raw(r, _W["loaders"], dominant)))
    import dm_bank_extract as X
    return dict(rows=out, peak_rss=X.peak_rss_bytes())


def lemmas_main(a) -> int:
    store = open_store(a.store)
    src = S.open_source(store.fetch)
    from signtranslator.eval import content_words as CW
    plan = lemma_plan(src.rows(), CW.load_lexicon())
    body = S.json_bytes(plan)
    print(json.dumps(dict(plan["counts"], sha256=hashlib.sha256(body).hexdigest())), flush=True)
    if a.upload:
        store.put(LEMMAS_KEY, body)
    return 0


def load_lemmas(store, sha: str) -> dict:
    raw = store.get(LEMMAS_KEY)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{LEMMAS_KEY}: SHA-256 differs from --lemmas-sha256")
    return json.loads(raw)


RULE_FILE = ROOT / "reports" / "dm_bank_tierb_rule.md"


def rule_declared(path: Path | None = None) -> bool:
    """The Tier B rule is declared: a ``Declared YYYY-MM-DD HH:MM UTC`` line in its first 4,000 bytes."""
    import re
    path = RULE_FILE if path is None else path
    try:
        head = path.read_bytes()[:4000].decode("utf-8", "replace")
    except OSError:
        return False
    return re.search(r"^Declared \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", head, re.M) is not None


def spot_main(a) -> int:
    store = open_store(a.store)
    if not a.smoke_lemmas:                                  # no S2b spotting before the rule is declared and pinned in code
        import dm_bank_build as BB
        BB.rule_pinned()
    if a.split == "bank-train":                               # reports/dm_bank_tierb_rule.md: bank-train only after a keep decision
        if not a.tierb_decision_sha256:
            raise SystemExit("bank-train spotting needs --tierb-decision-sha256 (the Tier B rule decides on bank-dev first)")
        import dm_bank_build as BB
        if not BB.load_decision(store, a.tierb_decision_sha256)["keep"]:
            raise SystemExit("the Tier B decision dropped Tier B: bank-train is not spotted")
    spot_shard(store, load_lemmas(store, a.lemmas_sha256), a.split, a.shard, a.shards, workers=a.workers, null=a.null, smoke=a.smoke_lemmas,
               check_memory_for=a.check_memory_for)
    return 0


def assign_main(a) -> int:
    store = open_store(a.store)
    if a.split != "bank-train":
        raise SystemExit("the bank is assigned on bank-train only")
    key = f"{S.BANK_PREFIX}/{STAGE}/assign-{a.split}.jsonl"
    if store.exists(key):
        print(f"{key} exists", flush=True)
        return 0
    import dm_bank_build as BB
    keep = BB.load_decision(store, a.tierb_decision_sha256)["keep"]        # the Tier B verdict decides whether Tier B spans join
    results = []
    for k in range(a.shards if keep else 0):
        sk = f"{S.BANK_PREFIX}/{STAGE}/spot-{a.split}/{k:03d}-of-{a.shards:03d}.jsonl"
        if not store.exists(sk):
            raise SystemExit(f"spot shard {k} of {a.shards} missing")
        results += [json.loads(x) for x in store.get(sk).decode().splitlines() if x.strip()]
    sources = [x for x in (a.tier_a_sha256, a.tier_a_absent_validation_sha256, a.tier_a) if x]
    if len(sources) != 1:
        raise SystemExit("give exactly one Tier A source: --tier-a-sha256 (its merged spans), --tier-a-absent-validation-sha256 (the "
                         "stored validation that chose no gate or voided Tier A), or --tier-a (a local file, tests)")
    lem = load_lemmas(store, a.lemmas_sha256)
    weeks = S.bank_dev_weeks({c["episode"] for c in lem["clips"].values()}, pinned=lem["weeks_sha256"])
    items_a: dict = {}
    import dm_tier_a as TA
    if a.tier_a_sha256:                                  # Tier A's merged spans from the store (dm_tier_a.py merge)
        body = store.get(TA.MERGED_KEY)
        if hashlib.sha256(body).hexdigest() != a.tier_a_sha256:
            raise SystemExit(f"{TA.MERGED_KEY}: SHA-256 differs from --tier-a-sha256")
        tier_a = read_tier_a(body=body)
        items_a = {json.loads(x)["clip"]: json.loads(x)["item"] for x in body.decode().splitlines() if x.strip()}
    elif a.tier_a_absent_validation_sha256:              # Tier A does not run: proven by its stored validation, not assumed
        raw = store.get(TA.VALIDATION_KEY)
        if hashlib.sha256(raw).hexdigest() != a.tier_a_absent_validation_sha256:
            raise SystemExit(f"{TA.VALIDATION_KEY}: SHA-256 differs from --tier-a-absent-validation-sha256")
        try:
            TA.chosen_gate(json.loads(raw))
        except SystemExit as why:
            print(f"Tier A absent: {why}", flush=True)
        else:
            raise SystemExit("the Tier A validation chose a gate and is not void: Tier A runs, give --tier-a-sha256")
        tier_a = {}
    else:
        tier_a = read_tier_a(a.tier_a)
    if not keep and not tier_a:
        raise SystemExit("no bank: the Tier B verdict dropped Tier B and Tier A has no spans")
    out, counts = assign_clips(results, tier_a, weeks=weeks, items_a=items_a)
    store.put(key, "".join(json.dumps(o, sort_keys=True) + "\n" for o in out).encode())
    print(f"S2B-ASSIGN-DONE {json.dumps(counts)}", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features")
    f.add_argument("--store", default="r2"); f.add_argument("--plan-sha256", required=True)
    f.add_argument("--shard", type=int, default=0); f.add_argument("--shards", type=int, default=1); f.add_argument("--workers", type=int, default=6)
    f.add_argument("--check-memory-for", type=int, default=0, help="fail if the peak worker RSS x this many workers exceeds 85% of the limit")
    lm = sub.add_parser("lemmas")
    lm.add_argument("--store", default="r2"); lm.add_argument("--upload", action="store_true")
    sp = sub.add_parser("spot")
    sp.add_argument("--store", default="r2"); sp.add_argument("--lemmas-sha256", required=True)
    sp.add_argument("--split", choices=S.SPLITS, required=True); sp.add_argument("--null", type=int, default=0)
    sp.add_argument("--shard", type=int, default=0); sp.add_argument("--shards", type=int, default=1); sp.add_argument("--workers", type=int, default=6)
    sp.add_argument("--smoke-lemmas", type=int, default=0, help="smoke: the shard's first N lemmas only, timed, nothing written")
    sp.add_argument("--tierb-decision-sha256", default=None, help="bank-train only: the stored Tier B decision, which must keep Tier B")
    sp.add_argument("--check-memory-for", type=int, default=0, help="smoke: fail if the peak worker RSS x this many workers exceeds 85% of the limit")
    asg = sub.add_parser("assign")
    asg.add_argument("--store", default="r2"); asg.add_argument("--split", default="bank-train"); asg.add_argument("--shards", type=int, default=1)
    asg.add_argument("--tier-a", default=None, help="a local Tier A JSONL (tests and small runs)")
    asg.add_argument("--tier-a-sha256", default=None, help="Tier A's merged spans on the store (dm_tier_a.py merge), by SHA-256")
    asg.add_argument("--tier-a-absent-validation-sha256", default=None,
                     help="Tier A does not run: the stored s2a/validation.json (by SHA-256) that chose no gate or voided it")
    asg.add_argument("--lemmas-sha256", required=True)
    asg.add_argument("--tierb-decision-sha256", required=True, help="the stored Tier B verdict: a drop assigns Tier A's spans only")
    a = p.parse_args(argv)
    return dict(features=features_main, lemmas=lemmas_main, spot=spot_main, assign=assign_main)[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
