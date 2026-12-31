"""DailyMoth-70h training-use rule: only clips from episodes outside the val/test episodes may be trained on.

DailyMoth-70h (CC BY-NC 4.0) samples val and test clips from the same source videos ("episodes") as train: all 278 val/test
episodes (2022-02-01 to 2023-04-27) also hold train clips, 30.2 of train's 65.8 h. Val and test are the project's fresh held-out
evaluation pool (``reports/research/fresh_eval_set_plan.md``), so any training manifest built from DailyMoth train must drop every
clip whose episode (or, conservatively, whose broadcast day or its ISO week) appears in val or test. That leaves 20,392 clips,
35.44 h (computed from the stored manifests: 20,491 clips, 35.59 h by episode and day on 2026-12-29, minus the 99 clips of the
week-level exclusion declared 2026-12-30). Builders call :func:`training_clips` and :func:`assert_training_safe`.

The same rule covers the **raw videos** of the full mirror (``acquisition/2026-12-29-v1/dailymoth-70h-full/raw/raw_videos.tar.gz``:
496 members ``dailymoth-70h/raw_videos/<episode>.mp4``, one per episode, the episodes of ``srt_data.tsv``): 278 of them are
evaluation episodes and must never be cut into training data (:func:`raw_videos_for_training`, :func:`assert_raw_training_safe`);
with the week-level exclusion, 279 are refused and 217 kept.

Clip names are ``<7-digit index>-<episode>.mp4``; the episode is ``YYYY.M.D`` optionally followed by a suffix (``2021.1.4_political``,
``2023.4.24_d``). Split TSVs are tab-separated ``video_name, duration, caption`` with an optional ``video_name`` header line.

**Guard.** :func:`guard_training_records` is called by the guarded training datasets (``signtranslator.data.guarded_datasets``:
subclasses of ``TextMotionDataset``, ``ManifestMotionDataset``, ``StateTextDataset`` and the recogniser's ``GlossMotionDataset``, which
every training entry point binds under the base names; the base modules stay untouched because RC0 pins them): any record that comes from DailyMoth (corpus or
source naming it) must name its episode (``source.episode``, ``source.clip``, ``source.raw_video`` or a clip-shaped ``sign``) and that
episode, its broadcast day and its ISO week must be outside the frozen evaluation set ``data/dailymoth_eval_episodes.json`` (278
episodes, SHA-pinned). A DailyMoth record without a derivable episode is refused (fail closed). ``tests/test_dailymoth_training_use.py``
also checks statically that every module mentioning the DailyMoth data goes through this module.

**Days are compared as integers** (``day_key``: ``(y, m, d)``), so ``2022.06.14`` and ``2022.6.14`` are the same day (review N3).

**Week-level exclusion (declared 2026-12-30, review D1).** Besides the evaluation episodes and broadcast days, every training clip
and raw video whose broadcast day falls in the **ISO week of an evaluation day** is excluded: stories continue across consecutive
broadcasts, and the rule's section 2 names exactly this straddle. On the stored manifests it drops one more episode,
``WEEK_EXCLUDED_EPISODES`` (``2022.1.31``, the Monday of 2022-W05, whose Tuesday 2022-02-01 is the first evaluation day; 99 clips,
0.15 h), and every kept day is before ``KEPT_DAYS_BEFORE`` (an independent invariant the builder checks).

**Captions** (review B1/B2): the filtered prefix is caption-clean by construction. A local step on the Mac
(``scripts/dm70_train_caption_drops.py``, secret by path) runs the declared fresh-set rule's own matcher (``dm70_fresh_set.NearIndex``:
exact, one-edit, Jaccard, containment in both directions) against the pinned evaluation sets and the protected keyed-hash copies, and
writes a drop list (clip names and SRT row ids, no text). **The list is private**: naming a clip that matches a protected or fresh-test
text would reveal that text, so it never enters this (public) repository. It lives in ``~/.sign-translator-ops/private/`` and on R2 at
``CAPTION_DROPS_KEY``; the repository keeps only its SHA-256 (``CAPTION_DROPS_SHA256``) and counts. The pod build fetches it by that
pin, drops those rows and records the check (counts only) in ``MANIFEST.json``; :class:`GuardedFetch` refuses every filtered-prefix read unless that
``MANIFEST.json`` records it (:func:`check_filtered_manifest`).
"""
from __future__ import annotations

import dataclasses
import datetime
import functools
import hashlib
import json
from pathlib import Path, PurePosixPath
import posixpath
import re
import sys

DAY = re.compile(r"\d{4}\.\d{1,2}\.\d{1,2}")
#: the stored manifests' facts (2026-12-29; re-pinned 2026-12-30 with the week-level exclusion, which drops 99 clips, 0.15 h, of
#: episode 2022.1.31): a builder whose numbers differ is reading other manifests and must stop
EXPECTED = dict(eval_episodes=278, train_clips_kept=20392, train_hours_kept=35.44)
#: declared 2026-12-30 (review D1): the train episodes excluded only by the ISO-week rule (the builder checks this list exactly)
WEEK_EXCLUDED_EPISODES = ("2022.1.31",)
#: independent date invariant: every kept training day is before this one (the Monday of the first evaluation ISO week, 2022-W05)
KEPT_DAYS_BEFORE = (2022, 1, 31)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EVAL_FILE = DATA_DIR / "dailymoth_eval_episodes.json"
EVAL_EPISODES_SHA256 = "d335328e164aa9effc5ac7fad0a4ad1a86185548e5498d1732fed506e4a6df53"
RAW_VIDEOS = 496
#: mirror directory names: no training key may contain them, however it is spelled (review N2)
MIRROR_NAMES = ("dailymoth-70h-full", "dailymoth-70h-v1")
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
    """The broadcast day as written (``2023.4.24_d`` -> ``2023.4.24``); compare days with :func:`day_key`, never with this string."""
    return DAY.match(episode).group(0)


def day_key(episode: str) -> tuple:
    """``(y, m, d)`` integers of an episode's broadcast day (``2022.06.14`` and ``2022.6.14`` alike). An impossible date raises."""
    m = DAY.match(str(episode))
    if not m:
        raise ValueError(f"DailyMoth episode without a dated name: {episode!r}")
    y, mo, d = (int(x) for x in m.group(0).split("."))
    datetime.date(y, mo, d)                                     # ValueError on an impossible date (fail closed)
    return (y, mo, d)


def week_key(episode: str) -> tuple:
    """``(ISO year, ISO week)`` of an episode's broadcast day."""
    return tuple(datetime.date(*day_key(episode)).isocalendar()[:2])


@functools.lru_cache(maxsize=8)
def _calendar(episodes: frozenset) -> tuple:
    """(evaluation days, evaluation ISO weeks) of an episode set."""
    days = frozenset(day_key(e) for e in episodes)
    return days, frozenset(tuple(datetime.date(*d).isocalendar()[:2]) for d in days)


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
    """True when the clip's episode, its broadcast day or its ISO week is an evaluation episode's."""
    return _blocked(clip.episode, episodes)


def training_clips(train: list[Clip], val: list[Clip], test: list[Clip]) -> tuple[list[Clip], dict]:
    """(train clips allowed for training, summary). Excluded: evaluation episodes, their broadcast days, and (declared 2026-12-30)
    their ISO weeks; the summary lists the train episodes excluded by the week rule alone."""
    eps = frozenset(eval_episodes(val, test))
    days, weeks = _calendar(eps)
    kept = [c for c in train if c.episode not in eps and day_key(c.episode) not in days and week_key(c.episode) not in weeks]
    week_only = [c for c in train if c.episode not in eps and day_key(c.episode) not in days and week_key(c.episode) in weeks]
    summary = dict(eval_episodes=len(eps), train_clips=len(train), train_hours=round(sum(c.seconds for c in train) / 3600, 2),
                   train_clips_kept=len(kept), train_hours_kept=round(sum(c.seconds for c in kept) / 3600, 2),
                   train_episodes_kept=len({c.episode for c in kept}),
                   week_excluded_episodes=sorted({c.episode for c in week_only}), week_excluded_clips=len(week_only),
                   week_excluded_hours=round(sum(c.seconds for c in week_only) / 3600, 2))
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
    days, weeks = _calendar(frozenset(episodes))
    return episode in episodes or day_key(episode) in days or week_key(episode) in weeks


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
    """DailyMoth by corpus or source: ``dailymoth``, ``daily-moth`` or ``dm70`` anywhere in either (review N8; any source key under
    ``FILTERED_PREFIX`` names ``dailymoth``)."""
    corpus = str(record.get("corpus") or "").lower()
    source = json.dumps(record.get("source") or {}, sort_keys=True).lower()
    return any(w in text for w in ("dailymoth", "daily-moth", "dm70") for text in (corpus, source))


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
    """True when the episode, its broadcast day or that day's ISO week belongs to val/test (all val+test days and weeks: the fresh
    set's dev/test are week-disjoint over them, so every one of those weeks is excluded from training)."""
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

def normalise_key(key: str) -> str:
    """The key a directory store resolves: no ``..`` segment (refused), leading ``./`` and ``/`` stripped, ``//`` and ``/./``
    collapsed (review N2)."""
    k = str(key).replace("\\", "/")
    if ".." in k.split("/"):
        raise PermissionError(f"training read of a key with a '..' segment refused: {k}")
    k = posixpath.normpath("/" + k).lstrip("/")
    return "" if k == "." else k


def guard_key(key: str) -> str:
    """Refuse a training read of a DailyMoth mirror key (however spelled: ``..``, ``./``, ``//``, letter case), or of a
    filtered-prefix key whose episode is not allowed. Returns the normalised key."""
    k = normalise_key(key)
    low, raw_low = k.lower(), str(key).lower()
    if any(low.startswith(p.lower()) for p in MIRROR_PREFIXES) or any(n in low or n in raw_low for n in MIRROR_NAMES):
        raise PermissionError(f"training read of the DailyMoth mirror refused: {key} (read {FILTERED_PREFIX} instead)")
    if low.startswith(FILTERED_PREFIX.lower()):
        rel = k[len(FILTERED_PREFIX):]
        if rel.lower().startswith(("clips/", "raw_videos/", "segments/")):
            assert_names_training_safe([rel])
    return k


def check_filtered_manifest(raw) -> dict:
    """The filtered prefix's ``MANIFEST.json`` must record the caption check of the pinned drop list (``CAPTION_DROPS_SHA256``),
    the week-level exclusion and the frozen evaluation set; anything else (missing, older schema, other drop list) is refused."""
    try:
        doc = json.loads(raw)
    except (TypeError, ValueError) as e:
        raise PermissionError(f"{FILTERED_PREFIX}MANIFEST.json missing or unreadable: the filtered prefix is not usable ({e})") from None
    if not isinstance(doc, dict):
        doc = {}
    cc = doc.get("caption_check")
    problems = []
    if doc.get("schema") != FILTERED_SCHEMA:
        problems.append("schema")
    if (not isinstance(cc, dict) or cc.get("status") != "applied" or CAPTION_DROPS_SHA256 == "PENDING"
            or cc.get("drop_list_sha256") != CAPTION_DROPS_SHA256):
        problems.append("caption_check")
    if not isinstance(doc.get("week_exclusion"), dict) or doc["week_exclusion"].get("episodes") != list(WEEK_EXCLUDED_EPISODES):
        problems.append("week_exclusion")
    if doc.get("eval_episodes_sha256") != EVAL_EPISODES_SHA256:
        problems.append("eval_episodes_sha256")
    if problems:
        raise PermissionError(f"{FILTERED_PREFIX}MANIFEST.json does not record {problems}: the filtered prefix is not usable for training")
    return doc


class GuardedFetch:
    """A picklable ``fetch`` wrapper used by every training dataset: :func:`guard_key` before each read, and before the first
    filtered-prefix read, :func:`check_filtered_manifest` on that prefix's ``MANIFEST.json`` (read through the same fetch)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.filtered_checked = False

    def __call__(self, key: str, *args, **kwargs):
        k = guard_key(key)
        if k.lower().startswith(FILTERED_PREFIX.lower()) and not getattr(self, "filtered_checked", False):
            check_filtered_manifest(self.inner(FILTERED_PREFIX + "MANIFEST.json"))
            self.filtered_checked = True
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
#: the filtered prefix's MANIFEST.json schema that records the caption check (older schemas are refused by GuardedFetch)
FILTERED_SCHEMA = "dailymoth-train-filtered-2"
#: the caption drop list written by scripts/dm70_train_caption_drops.py on the Mac (clip names and SRT row ids, no text). PRIVATE:
#: never committed (the repository is public); stored here on R2 (training reads refuse the key: it names the mirror) and in
#: ~/.sign-translator-ops/private/. The repository pins only its SHA-256; the counts are pinned in the builder.
CAPTION_DROPS_KEY = "acquisition/2026-12-29-v1/dailymoth-70h-full-filtered-private/caption_drops.json"
CAPTION_DROPS_SHA256 = "4814fbf8c3376c149b580391c88875ffaa72b9acd6cb99708822ced58012b8e1"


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


def _rule():
    """The declared fresh-set rule's own module (``scripts/dm70_fresh_set.py``: ``text_key``, ``NearIndex``, ``keyed_tokens``)."""
    scripts = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    import dm70_fresh_set
    return dm70_fresh_set


def caption_hits(train_captions, eval_sets: dict, pinned: dict | None = None, protected: tuple | None = None) -> list:
    """[(index, reason)] of the training captions that the declared rule (``dm70_fresh_set.NearIndex``: exact, one-edit, word 5-gram
    Jaccard >= 0.8, containment) matches against a pinned evaluation set, **in both directions**: the caption tested against an index
    of the set's texts, and each set text tested against the caption (an evaluation text inside a longer training caption, reason
    ``...-reverse``). ``eval_sets``: {name: raw bytes}; every pinned set must be given and match its SHA-256. ``protected``: optional
    ``(keyed token tuples, secret)`` (the C20 and rater-draw copies, ``dm70_fresh_set.protected_index``'s inputs); captions are
    hashed with the same secret and reported as ``protected:<test>`` without the set's name. No text is returned."""
    F = _rule()
    pinned = PINNED_EVAL_TEXT_SETS if pinned is None else pinned
    if not pinned:
        raise RuntimeError("no evaluation text sets are pinned yet (PINNED_EVAL_TEXT_SETS): DailyMoth captions cannot be cleared")
    sources = {}
    for name, digest in pinned.items():
        raw = eval_sets.get(name)
        if raw is None or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"evaluation set {name}: missing or not the pinned bytes")
        sources[name] = [t for t in (tuple(F.text_key(x).split()) for x in eval_texts(raw)) if t]
    keys = [tuple(F.text_key(c).split()) for c in train_captions]
    queries = {name: keys for name in sources}
    if protected is not None:
        texts, secret = protected
        if not texts or not secret:
            raise ValueError("protected sets given without texts or secret")
        sources["protected"] = [tuple(t) for t in texts]
        queries["protected"] = [F.keyed_tokens(k, secret) if k else () for k in keys]
    hits: dict = {}
    for name, texts in sources.items():
        q = queries[name]
        index = F.NearIndex(texts)
        for i, t in enumerate(q):                                   # caption vs the set (exact, one-edit, Jaccard, caption inside a text)
            why = index.match(t) if t else None
            if why:
                hits.setdefault(i, f"{name}:{why}")
        post = {}
        for i, t in enumerate(q):
            for g in F.shingles(t):
                post.setdefault(g, set()).add(i)
        for e in texts:                                             # the set's text vs each caption sharing a 5-gram (text inside a caption)
            for i in sorted({i for g in F.shingles(e) for i in post.get(g, ())}):
                why = F.NearIndex([q[i]]).match(e)
                if why:
                    hits.setdefault(i, f"{name}:{why}-reverse")
    return sorted(hits.items())


def caption_leak_check(train_captions, eval_sets: dict, pinned: dict | None = None, protected: tuple | None = None) -> dict:
    """Refuse training captions that the declared rule matches against a pinned evaluation set (:func:`caption_hits`: exact, one-edit,
    Jaccard, containment both ways; optional protected copies). Returns {"checked": n, "matches": []}; raises on any match with
    indices and reasons only (never the text)."""
    captions = list(train_captions)
    hits = caption_hits(captions, eval_sets, pinned, protected)
    if hits:
        raise ValueError(f"{len(hits)} DailyMoth training captions match pinned evaluation text (first, by index: {hits[:5]})")
    return dict(checked=len(captions), matches=[])
