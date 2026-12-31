"""The DailyMoth news word bank's only door to DailyMoth data (design: ``reports/research/dm_news_word_bank.md``, branch
popsign-vocab-workstream; build: ``reports/dm_news_bank_build.md``).

Every bank stage (S1 extraction, S2b spotting, S3 gate and build) reads DailyMoth **only** through
``dailymoth.FILTERED_PREFIX`` and only with :class:`dailymoth.GuardedFetch`, which refuses the mirrors and refuses the filtered prefix
unless its ``MANIFEST.json`` records the caption check (``dailymoth.check_filtered_manifest``). This module adds what the bank needs on
top, and nothing else:

- :func:`open_source`: the guarded fetch, the checked manifest, and the two manifests the prefix holds (``train_allowed.tsv``,
  ``srt_allowed.tsv``), each by its SHA-256 recorded in ``MANIFEST.json``.
- :func:`pair_rows`: each kept training clip with its SRT row. ``srt_allowed.tsv`` lists the same captions, per episode, in the order of
  the clip indices (checked: same count, same caption text, row by row); a clip without its row, or an episode whose rows do not line up,
  stops the job (fail closed).
- :func:`raw_window`: where S1 cuts the raw video: the SRT span plus ``PAD_SECONDS`` on each side whenever the SRT span is sane
  (positive and at most ``MAX_SPAN_SECONDS``). The stored clip (cut at about the SRT span +- 0.5 s) must fit inside the window: when it is
  longer, the window is widened symmetrically to the clip's length (review N1, 2026-12-31: the earlier length-agreement rule sent 1,279
  rows to the fallback only because their clip was about 1.1 s shorter than the span + 1 s, and 410 because it was more than
  ``WIDEN_ABOVE_SECONDS`` longer; those 410 are now widened, the others keep span +- pad). Only an
  unparsed, reversed (or empty) or over-long SRT span falls back to the stored small clip (counted).
- :func:`bank_split`: **bank-dev** (20% of the training-safe episodes: whole ISO weeks taken in keyed-hash order until they hold 20% of
  the episodes; fixed here, and its result pinned by SHA-256, before any threshold exists) and **bank-train** (the rest). Thresholds are set on bank-dev only; the bank is built from bank-train only
  (:func:`assert_split`).
- :func:`derived_key` / :func:`guard_derived_key`: the private prefix the bank writes (``BANK_PREFIX``); every key there names a
  segment (``dailymoth.segment_name``) or a clip whose episode is checked again on every read and write.

No caption of a protected or evaluation set is opened here. The evaluation sets are opened only inside the guarded leak check of the S3
build (``scripts/dm_bank_build.py leak-check``, secret by path), as for the filter's own drop list.
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
from pathlib import PurePosixPath

from . import dailymoth as D

MANIFEST_KEY = D.FILTERED_PREFIX + "MANIFEST.json"
TRAIN_TSV = D.FILTERED_PREFIX + "manifests/train_allowed.tsv"
SRT_TSV = D.FILTERED_PREFIX + "manifests/srt_allowed.tsv"
#: the prefix's facts after S0 (2026-12-31 08:52 UTC): a source with other counts is not this one
EXPECTED = dict(clips=20390, episodes=217, hours=35.44)
#: the private prefix every bank stage writes (write-once). Not a mirror, not the filtered prefix: no evaluation episode can be under it
BANK_PREFIX = "acquisition/2026-12-29-v1/dm-news-bank-v1"
PAD_SECONDS = .5
MAX_SPAN_SECONDS = 20.
#: a stored clip longer than the span + 2 x pad by more than this widens the raw window to the clip's length (410 rows in S0's prefix)
WIDEN_ABOVE_SECONDS = 1.
#: bank-dev: ISO weeks in keyed-hash order until they hold 20% of the episodes (fixed 2026-12-31, before any threshold is set)
BANK_DEV_SALT = "dm-news-bank-v1|bank-dev|2026-12-31"
BANK_DEV_SHARE = .20
#: SHA-256 of the sorted bank-dev weeks of the S0 prefix's 217 episodes (computed 2026-12-31 before any threshold; the weeks are dates
#: and are not written here)
BANK_DEV_WEEKS_SHA256 = "37e9dfe10d66a3203c071209e86dbe1e680f9b15b2bbdc6683103af021d8a9b2"


@dataclasses.dataclass(frozen=True)
class ClipRow:
    clip: str                      # 0000464-2021.9.7.mp4
    episode: str
    seconds: float                 # the stored clip's length (train_allowed.tsv)
    caption: str
    srt_start: float | None        # the SRT row's span, seconds of the raw video
    srt_end: float | None

    @property
    def stem(self) -> str:
        return self.clip.rsplit(".", 1)[0]


# ---- the guarded source ------------------------------------------------------------------------------------------------

class Source:
    """The guarded fetch and the checked manifests of the filtered prefix (``open_source``)."""

    def __init__(self, fetch, manifest: dict, train_raw: bytes, srt_raw: bytes) -> None:
        self.fetch, self.manifest = fetch, manifest
        self.train_raw, self.srt_raw = train_raw, srt_raw
        self.objects = {o["key"]: o for o in manifest.get("objects", ())}

    def object(self, key: str) -> dict:
        """The manifest's record ``{key, bytes, sha256}`` of a stored clip or raw video (refused when the manifest does not list it)."""
        D.guard_key(key)
        if key not in self.objects:
            raise PermissionError(f"{key}: not an object of the filtered prefix's MANIFEST.json")
        return self.objects[key]

    def get(self, key: str) -> bytes:
        """A clip's or raw video's bytes through the guarded fetch, checked against the manifest's SHA-256."""
        rec = self.object(key)
        raw = self.fetch(key)
        if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError(f"{key}: bytes differ from the filtered prefix's MANIFEST.json")
        return raw

    def rows(self) -> list[ClipRow]:
        return pair_rows(self.train_raw, self.srt_raw)


def open_source(fetch) -> Source:
    """The filtered prefix through ``GuardedFetch`` (a bare fetch is wrapped): the manifest must record the caption check, and the two
    manifests must be the bytes it lists. The counts must be the S0 prefix's (``EXPECTED``)."""
    fetch = D.guarded_fetch(fetch)
    if not isinstance(fetch, D.GuardedFetch):
        raise PermissionError("the bank reads DailyMoth only through dailymoth.GuardedFetch")
    doc = D.check_filtered_manifest(fetch(MANIFEST_KEY))
    pins = {m["key"]: m["sha256"] for m in doc.get("manifests", ())}
    raws = {}
    for key in (TRAIN_TSV, SRT_TSV):
        raw = fetch(key)
        if pins.get(key) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"{key}: not the bytes MANIFEST.json lists")
        raws[key] = raw
    src = Source(fetch, doc, raws[TRAIN_TSV], raws[SRT_TSV])
    clips = [k for k in src.objects if k.startswith(D.FILTERED_PREFIX + "clips/")]
    raw_videos = [k for k in src.objects if k.startswith(D.FILTERED_PREFIX + "raw_videos/")]
    D.assert_names_training_safe([PurePosixPath(k).name for k in clips + raw_videos])
    if len(clips) != EXPECTED["clips"] or len(raw_videos) != EXPECTED["episodes"]:
        raise ValueError(f"the filtered prefix holds {len(clips)} clips and {len(raw_videos)} raw videos, not {EXPECTED}")
    return src


# ---- clips and their SRT rows ---------------------------------------------------------------------------------------------

def srt_seconds(stamp: str) -> float:
    """``00:01:02,345`` -> 62.345 (hours may exceed two digits; refused when not this shape)."""
    hms, ms = stamp.strip().split(",")
    h, m, s = hms.split(":")
    if not (h.isdigit() and m.isdigit() and s.isdigit() and ms.isdigit()):
        raise ValueError(f"not an SRT timestamp: {stamp!r}")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def pair_rows(train_raw: bytes | str, srt_raw: bytes | str) -> list[ClipRow]:
    """Every training clip with its SRT row (module docstring). Every name must be training-safe; the counts must match row for row."""
    t = train_raw.decode("utf-8") if isinstance(train_raw, bytes) else train_raw
    s = srt_raw.decode("utf-8") if isinstance(srt_raw, bytes) else srt_raw
    clips: dict[str, list] = {}
    for line in t.splitlines():
        if not line.strip() or line.startswith("video_name\t"):
            continue
        name, dur, caption = line.split("\t", 2)
        ep = D.episode_of(name)
        clips.setdefault(ep, []).append((int(name[:7]), name, float(dur), caption))
    srt: dict[str, list] = {}
    for line in s.splitlines()[1:]:
        if not line.strip():
            continue
        ep, a, b, caption = line.split("\t", 3)
        srt.setdefault(ep, []).append((a, b, caption))
    D.assert_names_training_safe([c[1] for rows in clips.values() for c in rows])
    D.assert_names_training_safe([f"dailymoth-70h/raw_videos/{ep}.mp4" for ep in srt])
    if set(clips) != set(srt):
        raise ValueError("the clips' episodes and the SRT rows' episodes differ")
    out = []
    for ep in sorted(clips):
        rows, subs = sorted(clips[ep]), srt[ep]
        if len(rows) != len(subs):
            raise ValueError(f"episode {ep}: {len(rows)} clips but {len(subs)} SRT rows")
        for (_, name, dur, caption), (a, b, sub_caption) in zip(rows, subs):
            if caption != sub_caption:
                raise ValueError(f"episode {ep}: clip {name}'s caption is not its SRT row's (rows out of order)")
            try:
                start, end = srt_seconds(a), srt_seconds(b)
            except ValueError:
                start = end = None
            out.append(ClipRow(name, ep, dur, caption, start, end))
    return out


def raw_window(row: ClipRow, pad: float = PAD_SECONDS) -> tuple[float, float] | None:
    """(start, stop) seconds of the raw video for S1, or None when the SRT span is unusable: unparsed, reversed or empty, or longer than
    ``MAX_SPAN_SECONDS`` (module docstring). The window is the span +- ``pad``, widened symmetrically so the stored clip's length fits."""
    a, b = row.srt_start, row.srt_end
    if a is None or b is None or not (0 <= a < b) or b - a > MAX_SPAN_SECONDS:
        return None
    excess = float(row.seconds) - (b - a + 2 * pad)
    extra = excess if excess > WIDEN_ABOVE_SECONDS else 0.     # within a second: the usual cut jitter, the window stays span +- pad
    start, stop = a - pad - extra / 2, b + pad + extra / 2
    if start < 0:                                    # keep the length at the video's start
        start, stop = 0., stop - start
    return round(start, 3), round(stop, 3)


def segment(row: ClipRow, pad: float = PAD_SECONDS) -> str | None:
    """The segment name of a row's raw cut (``<episode>@<ms>-<ms>``), or None (the small clip is the fallback)."""
    w = raw_window(row, pad)
    return None if w is None else D.segment_name(row.episode, *w)


# ---- bank-dev and bank-train -----------------------------------------------------------------------------------------------

def iso_week(episode: str) -> str:
    y, w = D.week_key(episode)
    return f"{y}-W{w:02d}"


def week_rank(week: str) -> int:
    """The keyed hash of an ISO week (``BANK_DEV_SALT``): the order in which weeks join bank-dev."""
    return int.from_bytes(hashlib.sha256(f"{BANK_DEV_SALT}|{week}".encode()).digest()[:8], "big")


def bank_dev_weeks(episodes, *, pinned: str | None = None) -> frozenset:
    """The bank-dev ISO weeks: weeks in keyed-hash order (``week_rank``) until they hold at least ``BANK_DEV_SHARE`` of ``episodes``.
    For the S0 prefix's 217 episodes the result is pinned by its SHA-256 (``BANK_DEV_WEEKS_SHA256``; the weeks themselves are dates and
    stay out of the repository): another result is refused, so the split cannot move once thresholds exist."""
    eps = sorted(set(episodes))
    if not eps:
        raise ValueError("no episodes")
    for e in eps:
        if D.blocked_episode(e):
            raise PermissionError(f"{e}: an evaluation episode, day or week is never in the bank")
    by_week: dict[str, int] = {}
    for e in eps:
        by_week[iso_week(e)] = by_week.get(iso_week(e), 0) + 1
    need, have, out = BANK_DEV_SHARE * len(eps), 0, []
    for w in sorted(by_week, key=lambda w: (week_rank(w), w)):
        if have >= need:
            break
        out.append(w)
        have += by_week[w]
    weeks = frozenset(out)
    if pinned is not None and weeks_sha256(weeks) != pinned:
        raise ValueError("the bank-dev weeks differ from the pinned ones (BANK_DEV_WEEKS_SHA256): the episode set is not S0's")
    return weeks


def weeks_sha256(weeks) -> str:
    return hashlib.sha256("\n".join(sorted(weeks)).encode()).hexdigest()


def bank_split(episodes, *, pinned: str | None = None) -> dict[str, list[str]]:
    """{"bank-dev": [...], "bank-train": [...]} of training-safe episodes (each checked). ``pinned``: the expected weeks' SHA-256
    (``BANK_DEV_WEEKS_SHA256`` for the S0 prefix)."""
    eps = sorted(set(episodes))
    D.assert_names_training_safe([f"dailymoth-70h/raw_videos/{e}.mp4" for e in eps])
    weeks = bank_dev_weeks(eps, pinned=pinned)
    dev = [e for e in eps if iso_week(e) in weeks]
    return {"bank-dev": dev, "bank-train": [e for e in eps if iso_week(e) not in weeks]}


SPLITS = ("bank-dev", "bank-train")


def assert_split(episodes, split: str, weeks: frozenset) -> int:
    """Refuse any episode outside ``split`` given the bank-dev ``weeks`` (an evaluation episode is refused first). Thresholds read
    bank-dev only; the bank build reads bank-train only."""
    if split not in SPLITS:
        raise ValueError(f"split {split!r}: one of {SPLITS}")
    n, bad = 0, []
    for e in episodes:
        n += 1
        if D.blocked_episode(e):
            raise PermissionError(f"{e}: an evaluation episode, day or week is never in the bank")
        if (split == "bank-dev") != (iso_week(e) in weeks):
            bad.append(e)
    if bad:
        raise PermissionError(f"{len(bad)} episodes are not {split} (first: {bad[:3]})")
    return n


# ---- the bank's own private prefix ---------------------------------------------------------------------------------------------

def derived_key(stage: str, kind: str, name: str, suffix: str) -> str:
    """``BANK_PREFIX/<stage>/<kind>/<name><suffix>`` for a segment or clip ``name`` (checked)."""
    key = f"{BANK_PREFIX}/{stage}/{kind}/{name}{suffix}"
    guard_derived_key(key)
    return key


def guard_derived_key(key: str) -> str:
    """A key under ``BANK_PREFIX``: no mirror name, no ``..``; a per-item key's name must be a training-safe clip or segment."""
    k = D.normalise_key(key)
    if not k.startswith(BANK_PREFIX + "/"):
        raise PermissionError(f"{key}: not under the bank's prefix {BANK_PREFIX}/")
    if any(n in k.lower() for n in D.MIRROR_NAMES):
        raise PermissionError(f"{key}: names a DailyMoth mirror")
    parts = k[len(BANK_PREFIX) + 1:].split("/")
    if len(parts) >= 3 and parts[1] in ITEM_KINDS:
        D.assert_names_training_safe([item_name(parts[-1])])
    return k


#: the per-item folders of a stage: their file names are items (a segment or a clip stem) plus a suffix
ITEM_KINDS = ("landmarks", "states", "reports")
ITEM_SUFFIXES = (".npz", ".json")


def item_name(file_name: str) -> str:
    """The item of a per-item file name (``2021.9.7@3270-7307.npz`` -> the segment; ``0000464-2021.9.7.json`` -> the clip stem)."""
    for suffix in ITEM_SUFFIXES:
        if file_name.endswith(suffix):
            return file_name[: -len(suffix)]
    raise PermissionError(f"{file_name}: not a per-item file ({ITEM_SUFFIXES})")


def manifest_summary(doc: dict) -> dict:
    """Counts only (no names) of the filtered prefix's manifest, for job logs."""
    cc = doc.get("caption_check") or {}
    return dict(schema=doc.get("schema"), clips=sum(1 for o in doc.get("objects", ()) if "/clips/" in o["key"]),
                raw_videos=sum(1 for o in doc.get("objects", ()) if "/raw_videos/" in o["key"]),
                caption_check=cc.get("status"), dropped=cc.get("dropped"),
                summary={k: (doc.get("summary") or {}).get(k) for k in ("train_clips_kept", "train_hours_kept", "train_episodes_kept")})


def json_bytes(doc) -> bytes:
    return json.dumps(doc, indent=1, sort_keys=True).encode()


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = ["MANIFEST_KEY", "TRAIN_TSV", "SRT_TSV", "EXPECTED", "BANK_PREFIX", "PAD_SECONDS", "BANK_DEV_SALT", "BANK_DEV_SHARE",
           "ClipRow", "Source", "open_source", "srt_seconds", "pair_rows", "raw_window", "segment", "iso_week", "week_rank", "bank_dev_weeks", "weeks_sha256", "BANK_DEV_WEEKS_SHA256",
           "bank_split", "SPLITS", "assert_split", "derived_key", "guard_derived_key", "manifest_summary"]


# ---- the bank's store: guarded reads, write-once writes under BANK_PREFIX only ------------------------------------------------------

class BankStore:
    """Reads: the filtered prefix through ``GuardedFetch`` (``fetch``), and the bank's own prefix (``guard_derived_key``); every other key
    (a mirror, an evaluation set, another run's outputs) is refused. Writes: under ``BANK_PREFIX`` only, write-once (identical bytes
    accepted, other bytes refused)."""

    def __init__(self, store, extra_reads: tuple = ()) -> None:
        self._s = store
        self.fetch = D.GuardedFetch(store.get)
        self.extra_reads = frozenset(extra_reads)       # exact keys outside both prefixes a stage may read (e.g. ASLLRP inputs)

    def get(self, key: str) -> bytes:
        k = D.normalise_key(key)
        if k.lower().startswith(D.FILTERED_PREFIX.lower()):
            return self.fetch(key)
        if k.startswith(BANK_PREFIX + "/"):
            guard_derived_key(k)
            return self._s.get(k)
        if k in self.extra_reads:
            D.guard_key(k)
            return self._s.get(k)
        raise PermissionError(f"{key}: not readable by a bank stage")

    def exists(self, key: str) -> bool:
        k = D.normalise_key(key)
        if k.startswith(BANK_PREFIX + "/"):
            guard_derived_key(k)
            return self._s.exists(k)
        if k.lower().startswith(D.FILTERED_PREFIX.lower()) or k in self.extra_reads:
            D.guard_key(k)
            return self._s.exists(k)
        raise PermissionError(f"{key}: not readable by a bank stage")

    def list(self, prefix: str) -> list:
        k = D.normalise_key(prefix)
        if not k.startswith(BANK_PREFIX + "/"):
            raise PermissionError(f"{prefix}: a bank stage lists its own prefix only")
        return self._s.list(k)

    def put(self, key: str, payload: bytes) -> str:
        k = guard_derived_key(key)
        digest = hashlib.sha256(payload).hexdigest()
        if self._s.exists(k):
            if hashlib.sha256(self._s.get(k)).hexdigest() != digest:
                raise PermissionError(f"{k}: already stored with other bytes (write-once)")
            return digest
        self._s.put(k, payload)
        return digest


def make_store(spec: str):
    """``r2`` (credentials from the environment) or ``dir:/path``: the bank's own store factory (review N8: the bank's stages do not import
    ``scripts/train_text_to_motion.py``, whose import closure is a training entry point's)."""
    import os
    from pathlib import Path
    from .text_motion_dataset import DirectoryStore, R2Store
    if spec == "r2":
        return R2Store(os.environ)
    if spec.startswith("dir:"):
        return DirectoryStore(Path(spec[4:]))
    raise ValueError("store must be 'r2' or 'dir:/path'")
