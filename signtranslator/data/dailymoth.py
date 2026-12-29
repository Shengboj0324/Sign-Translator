"""DailyMoth-70h training-use rule: only clips from episodes outside the val/test episodes may be trained on.

DailyMoth-70h (CC BY-NC 4.0) samples val and test clips from the same source videos ("episodes") as train: all 278 val/test
episodes (2022-02-01 to 2023-04-27) also hold train clips, 30.2 of train's 65.8 h. Val and test are the project's fresh held-out
evaluation pool (``reports/research/fresh_eval_set_plan.md``), so any training manifest built from DailyMoth train must drop every
clip whose episode (or, conservatively, whose broadcast day) appears in val or test. That leaves 20,491 clips, 35.59 h (computed
from the stored manifests on 2026-12-29). Builders call :func:`training_clips` and :func:`assert_training_safe`.

The same rule covers the **raw videos** of the full mirror (``acquisition/2026-12-29-v1/dailymoth-70h-full/raw/raw_videos.tar.gz``:
496 members ``dailymoth-70h/raw_videos/<episode>.mp4``, one per episode, the episodes of ``srt_data.tsv``): 278 of them are
evaluation episodes and must never be cut into training data (:func:`raw_videos_for_training`, :func:`assert_raw_training_safe`).

Clip names are ``<7-digit index>-<episode>.mp4``; the episode is ``YYYY.M.D`` optionally followed by a suffix (``2021.1.4_political``,
``2023.4.24_d``). Split TSVs are tab-separated ``video_name, duration, caption`` with an optional ``video_name`` header line.

**Guard.** :func:`guard_training_records` is called by the guarded training datasets (``signtranslator.data.guarded_datasets``:
subclasses of ``TextMotionDataset``, ``ManifestMotionDataset``, ``StateTextDataset`` and the recogniser's ``GlossMotionDataset``, which
every training entry point binds under the base names; the base modules stay untouched because RC0 pins them): any record that comes from DailyMoth (corpus or
source naming it) must name its episode (``source.episode``, ``source.clip``, ``source.raw_video`` or a clip-shaped ``sign``) and that
episode, and its broadcast day, must be outside the frozen evaluation set ``data/dailymoth_eval_episodes.json`` (278 episodes,
SHA-pinned). A DailyMoth record without a derivable episode is refused (fail closed). ``tests/test_dailymoth_training_use.py`` also
checks statically that every module mentioning the DailyMoth data goes through this module.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

DAY = re.compile(r"\d{4}\.\d{1,2}\.\d{1,2}")
#: the stored manifests' facts (2026-12-29): a builder whose numbers differ is reading other manifests and must stop
EXPECTED = dict(eval_episodes=278, train_clips_kept=20491, train_hours_kept=35.59)
EVAL_FILE = Path(__file__).resolve().parents[2] / "data" / "dailymoth_eval_episodes.json"
EVAL_EPISODES_SHA256 = "d335328e164aa9effc5ac7fad0a4ad1a86185548e5498d1732fed506e4a6df53"
RAW_VIDEOS = 496
#: where DailyMoth bytes live: the mirrors hold evaluation episodes, so training never reads them (GuardedFetch)
MIRROR_PREFIXES = ("acquisition/2026-12-29-v1/dailymoth-70h-full/", "acquisition/2026-10-17-v1/dailymoth-70h-v1/")
#: the only DailyMoth prefix a training job may read: train-split clips and raw videos of non-evaluation episodes and days
FILTERED_PREFIX = "acquisition/2026-12-29-v1/dailymoth-train-filtered/"
SEGMENT = re.compile(r"(?P<ep>\d{4}\.\d{1,2}\.\d{1,2}(?:_[A-Za-z0-9]+)?)@(?P<a>\d+)-(?P<b>\d+)")
CLIP = re.compile(r"\d{7}-(?P<ep>\d{4}\.\d{1,2}\.\d{1,2}(?:_[A-Za-z0-9]+)?)(?:\.(?:mp4|mov|mkv|webm))?")
RAW = re.compile(r"(?P<ep>\d{4}\.\d{1,2}\.\d{1,2}(?:_[A-Za-z0-9]+)?)\.(?:mp4|mov|mkv|webm)")


@dataclasses.dataclass(frozen=True)
class Clip:
    name: str
    seconds: float

    @property
    def episode(self) -> str:
        return episode_of(self.name)


def episode_of(clip_name: str) -> str:
    stem = clip_name.rsplit("/", 1)[-1]
    if "-" not in stem:
        raise ValueError(f"not a DailyMoth clip name: {clip_name!r}")
    ep = stem.split("-", 1)[1]
    for suffix in (".mp4", ".mov", ".mkv", ".webm"):
        if ep.endswith(suffix):
            ep = ep[: -len(suffix)]
    if not DAY.match(ep):
        raise ValueError(f"DailyMoth clip without a dated episode: {clip_name!r}")
    return ep


def day_of(episode: str) -> str:
    return DAY.match(episode).group(0)


def parse_split(raw: bytes | str) -> list[Clip]:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if cols[0] == "video_name":
            continue
        if len(cols) < 2:
            raise ValueError(f"split row with {len(cols)} columns")
        out.append(Clip(cols[0], float(cols[1])))
    return out


def eval_episodes(val: list[Clip], test: list[Clip]) -> frozenset:
    return frozenset(c.episode for c in (*val, *test))


def excluded(clip: Clip, episodes: frozenset) -> bool:
    """True when the clip's episode, or its broadcast day, is an evaluation episode's."""
    days = {day_of(e) for e in episodes}
    return clip.episode in episodes or day_of(clip.episode) in days


def training_clips(train: list[Clip], val: list[Clip], test: list[Clip]) -> tuple[list[Clip], dict]:
    """(train clips allowed for training, summary)."""
    eps = eval_episodes(val, test)
    days = {day_of(e) for e in eps}
    kept = [c for c in train if c.episode not in eps and day_of(c.episode) not in days]
    summary = dict(eval_episodes=len(eps), train_clips=len(train), train_hours=round(sum(c.seconds for c in train) / 3600, 2),
                   train_clips_kept=len(kept), train_hours_kept=round(sum(c.seconds for c in kept) / 3600, 2),
                   train_episodes_kept=len({c.episode for c in kept}))
    return kept, summary


def assert_training_safe(names, episodes: frozenset | None = None) -> None:
    """Raise if any DailyMoth name for training (clip, raw-video member or segment cut from a raw video) belongs to an evaluation
    episode or day, or does not parse (fail closed). ``episodes`` defaults to the frozen evaluation set."""
    assert_names_training_safe(names, episodes)


def check_expected(summary: dict) -> None:
    for k, v in EXPECTED.items():
        if summary[k] != v:
            raise ValueError(f"DailyMoth manifests differ from the stored ones: {k} {summary[k]}, expected {v}")


# ---- raw videos (full mirror) ---------------------------------------------------------------------------------------------------

def raw_episode_of(member_name: str) -> str:
    """The episode of a raw-video tar member (``dailymoth-70h/raw_videos/2021.12.7.mp4`` -> ``2021.12.7``)."""
    stem = PurePosixPath(member_name).name
    for suffix in (".mp4", ".mov", ".mkv", ".webm"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    if not DAY.fullmatch(stem.split("_", 1)[0]):
        raise ValueError(f"DailyMoth raw video without a dated episode: {member_name!r}")
    return stem


def _blocked(episode: str, episodes: frozenset) -> bool:
    return episode in episodes or day_of(episode) in {day_of(e) for e in episodes}


def raw_videos_for_training(member_names, episodes: frozenset | None = None) -> tuple[list[str], list[str]]:
    """(raw-video members allowed for training, members refused). Directory and non-video members are ignored."""
    episodes = eval_set() if episodes is None else episodes
    kept, refused = [], []
    for name in member_names:
        if name.endswith("/") or not name.lower().endswith((".mp4", ".mov", ".mkv", ".webm")):
            continue
        (refused if _blocked(raw_episode_of(name), episodes) else kept).append(name)
    return kept, refused


def assert_raw_training_safe(member_names, episodes: frozenset | None = None) -> None:
    _, refused = raw_videos_for_training(member_names, episodes)
    if refused:
        raise ValueError(f"{len(refused)} DailyMoth raw videos of val/test episodes in a training set (first: {refused[:3]})")


# ---- the frozen evaluation set and the training guard ------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def eval_set() -> frozenset:
    """The 278 val/test episodes, from ``data/dailymoth_eval_episodes.json`` (SHA-pinned)."""
    doc = json.loads(EVAL_FILE.read_text())
    eps = doc["episodes"]
    digest = hashlib.sha256(json.dumps(eps).encode()).hexdigest()
    if digest != EVAL_EPISODES_SHA256 or len(set(eps)) != EXPECTED["eval_episodes"]:
        raise ValueError(f"{EVAL_FILE}: evaluation episodes changed (sha {digest}, {len(set(eps))} episodes)")
    return frozenset(eps)


def is_dailymoth(record: dict) -> bool:
    corpus = str(record.get("corpus") or "").lower()
    source = json.dumps(record.get("source") or {}, sort_keys=True).lower()
    return "dailymoth" in corpus or "dailymoth" in source or "daily-moth" in corpus


def record_episode(record: dict) -> str | None:
    src = record.get("source") or {}
    if src.get("episode"):
        ep = str(src["episode"])
        return ep if DAY.match(ep) else None
    for field, parse in (("clip", episode_of_any), ("raw_video", episode_of_any), ("segment", episode_of_any)):
        if src.get(field):
            try:
                return parse(str(src[field]))
            except ValueError:
                return None
    try:
        return episode_of_any(str(record.get("sign") or ""))
    except ValueError:
        return None


def guard_training_records(records, episodes: frozenset | None = None) -> int:
    """Refuse any DailyMoth record of an evaluation episode or day, or without a derivable episode. Returns the number of DailyMoth
    records checked (0 for every other corpus: the check costs one string scan per record)."""
    checked, bad = 0, []
    for r in records:
        if not is_dailymoth(r):
            continue
        episodes = eval_set() if episodes is None else episodes
        checked += 1
        ep = record_episode(r)
        if ep is None or _blocked(ep, episodes):
            bad.append((r.get("sign"), ep))
    if bad:
        raise ValueError(f"{len(bad)} DailyMoth records refused for training (evaluation episode/day or no episode; first: {bad[:3]})")
    return checked


# ---- one parser for every DailyMoth name (fail closed) ---------------------------------------------------------------------------

def segment_name(episode: str, start: float, end: float) -> str:
    """The name of a segment cut from a raw video: ``<episode>@<start ms>-<end ms>`` (``2021.1.4_political@12000-15500``)."""
    if not DAY.fullmatch(episode.split("_", 1)[0]) or not 0 <= start < end:
        raise ValueError(f"bad segment {episode!r} {start}-{end}")
    return f"{episode}@{int(round(start * 1000))}-{int(round(end * 1000))}"


def episode_of_any(name: str) -> str:
    """The episode of a clip (``0000006-2022.6.14.mp4``), a raw-video member (``.../raw_videos/2022.6.14.mp4``) or a segment cut from a
    raw video (``2022.6.14@12000-15500``, optionally with a file suffix). Anything else raises: callers fail closed."""
    base = PurePosixPath(str(name)).name
    for pattern in (SEGMENT, CLIP, RAW):
        m = pattern.fullmatch(base) or (pattern is SEGMENT and pattern.fullmatch(base.rsplit(".", 1)[0]))
        if m:
            return m.group("ep")
    raise ValueError(f"not a DailyMoth clip, raw video or segment name: {name!r}")


def blocked_episode(episode: str, episodes: frozenset | None = None) -> bool:
    """True when the episode, or its broadcast day, belongs to val/test (all val+test days: the fresh set's dev/test will be
    day-disjoint 80/20 over them, so every one of those days is excluded from training)."""
    return _blocked(episode, eval_set() if episodes is None else episodes)


def assert_names_training_safe(names, episodes: frozenset | None = None) -> int:
    """Clips, raw-video members and raw-video segments alike: every name must parse (fail closed) and be outside val/test
    episodes and days. Returns the number checked."""
    episodes = eval_set() if episodes is None else episodes
    bad = []
    n = 0
    for name in names:
        n += 1
        try:
            ep = episode_of_any(name)
        except ValueError:
            bad.append((name, "unparsed"))
            continue
        if _blocked(ep, episodes):
            bad.append((name, ep))
    if bad:
        raise ValueError(f"{len(bad)} DailyMoth names refused for training (first: {bad[:3]})")
    return n


# ---- reads: training never touches a mirror ---------------------------------------------------------------------------------------

def guard_key(key: str) -> None:
    """Refuse a training read of a DailyMoth mirror key, or of a filtered-prefix key whose episode is not allowed."""
    k = str(key)
    if any(k.startswith(p) for p in MIRROR_PREFIXES):
        raise PermissionError(f"training read of the DailyMoth mirror refused: {k} (read {FILTERED_PREFIX} instead)")
    if k.startswith(FILTERED_PREFIX):
        rel = k[len(FILTERED_PREFIX):]
        if rel.startswith(("clips/", "raw_videos/", "segments/")):
            assert_names_training_safe([rel])


class GuardedFetch:
    """A picklable ``fetch`` wrapper used by every training dataset: :func:`guard_key` before each read."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def __call__(self, key: str, *args, **kwargs):
        guard_key(key)
        return self.inner(key, *args, **kwargs)


def guarded_fetch(fetch):
    if fetch is None or isinstance(fetch, GuardedFetch):
        return fetch
    return GuardedFetch(fetch)


# ---- captions: exact and near-duplicate check against the pinned evaluation sets --------------------------------------------------

#: {name: sha256 of the set's file} for the evaluation sets every DailyMoth training caption is checked against: the fresh held-out
#: sets declared 2026-12-29 12:38 UTC (branch fresh-eval-set-plan 158bdf7), stored under ``PINNED_EVAL_TEXT_KEYS``.
PINNED_EVAL_TEXT_SETS: dict = {
    "dm70-fresh-v1-test": "e637ff87e81946c31630fd0ca0d0fb926396be580b8613a27a999fc935e7e369",
    "dm70-fresh-v1-dev": "40af85a65c703633e087f5a99fbff59d7093bd0948c0e8cef7f12704a0c83737",
    "fleurs-devtest-fresh-v1": "95f3e82b4c1653d6ef380275d30319175f07f2dbac140ab11c0752d20bf2a951",
}
PINNED_EVAL_TEXT_KEYS: dict = {n: f"acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm70-fresh-v1/inputs/{n}.json"
                               for n in PINNED_EVAL_TEXT_SETS}
NEAR_MIN_TOKENS, JACCARD, SHINGLE = 4, 0.8, 5          # dm70_fresh_set.py's rule (exact, one-edit, word 5-gram Jaccard >= 0.8)


def text_key(text: str) -> str:
    from ..generation.compositional import normalise
    return " ".join(normalise(text))


def eval_texts(raw: bytes) -> list[str]:
    """The captions of an evaluation set file: a sentence-set JSON's ``records[].text`` (the fresh sets' format), else the last
    tab-separated field of each line (split TSVs). A JSON document without ``records`` texts raises (fail closed)."""
    text = raw.decode("utf-8")
    if text.lstrip().startswith(("{", "[")):
        doc = json.loads(text)
        records = doc.get("records") if isinstance(doc, dict) else doc
        out = [r["text"] for r in (records or []) if isinstance(r, dict) and isinstance(r.get("text"), str)]
        if not out:
            raise ValueError("evaluation set JSON without records[].text")
        return out
    return [line.split("\t")[-1] for line in text.splitlines() if line.strip()]


def _one_edit(tokens: tuple) -> set:
    return {tokens} | {tokens[:i] + tokens[i + 1:] for i in range(len(tokens))}


def _shingles(tokens: tuple) -> set:
    return {tokens[i:i + SHINGLE] for i in range(len(tokens) - SHINGLE + 1)}


def caption_leak_check(train_captions, eval_sets: dict, pinned: dict | None = None) -> dict:
    """Refuse training captions that equal, are one token edit from, or share word 5-gram Jaccard >= 0.8 with any caption of a
    pinned evaluation set. ``eval_sets``: {name: raw bytes of the set's text file}; every pinned set must be given and match its
    SHA-256. Returns {"checked": n, "matches": [(caption, set, kind)]}; raises on any match."""
    pinned = PINNED_EVAL_TEXT_SETS if pinned is None else pinned
    if not pinned:
        raise RuntimeError("no evaluation text sets are pinned yet (PINNED_EVAL_TEXT_SETS): DailyMoth captions cannot be cleared")
    import collections
    exact, edit, post, sh = {}, {}, collections.defaultdict(list), []
    for name, digest in pinned.items():
        raw = eval_sets.get(name)
        if raw is None or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"evaluation set {name}: missing or not the pinned bytes")
        for caption in eval_texts(raw):
            k = text_key(caption)
            if not k:
                continue
            exact[k] = name
            t = tuple(k.split())
            if len(t) >= NEAR_MIN_TOKENS:
                for e in _one_edit(t):
                    edit[e] = name
            g = _shingles(t)
            if g:
                post_i = len(sh)
                sh.append((g, name))
                for x in g:
                    post[x].append(post_i)
    matches, n = [], 0
    for cap in train_captions:
        n += 1
        k = text_key(cap)
        t = tuple(k.split())
        hit = None
        if k in exact:
            hit = (exact[k], "exact")
        elif len(t) >= NEAR_MIN_TOKENS and (_one_edit(t) & edit.keys()):
            hit = (edit[next(iter(_one_edit(t) & edit.keys()))], "one-edit")
        else:
            g = _shingles(t)
            if g:
                hits = collections.Counter(i for x in g for i in post.get(x, ()))
                for i, inter in hits.items():
                    if inter / len(g | sh[i][0]) >= JACCARD:
                        hit = (sh[i][1], "jaccard")
                        break
        if hit:
            matches.append((cap, *hit))
    if matches:
        raise ValueError(f"{len(matches)} DailyMoth training captions match pinned evaluation text (first: {matches[:3]})")
    return dict(checked=n, matches=[])
