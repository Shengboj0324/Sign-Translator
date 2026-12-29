"""DailyMoth-70h training-use rule: only clips from episodes outside the val/test episodes may be trained on.

DailyMoth-70h (CC BY-NC 4.0) samples val and test clips from the same source videos ("episodes") as train: all 278 val/test
episodes (2022-02-01 to 2023-04-27) also hold train clips, 30.2 of train's 65.8 h. Val and test are the project's fresh held-out
evaluation pool (``reports/research/fresh_eval_set_plan.md``), so any training manifest built from DailyMoth train must drop every
clip whose episode (or, conservatively, whose broadcast day) appears in val or test. That leaves 20,491 clips, 35.59 h (computed
from the stored manifests on 2026-12-29). Builders call :func:`training_clips` and :func:`assert_training_safe`.

Clip names are ``<7-digit index>-<episode>.mp4``; the episode is ``YYYY.M.D`` optionally followed by a suffix (``2021.1.4_political``,
``2023.4.24_d``). Split TSVs are tab-separated ``video_name, duration, caption`` with an optional ``video_name`` header line.
"""
from __future__ import annotations

import dataclasses
import re

DAY = re.compile(r"\d{4}\.\d{1,2}\.\d{1,2}")
#: the stored manifests' facts (2026-12-29): a builder whose numbers differ is reading other manifests and must stop
EXPECTED = dict(eval_episodes=278, train_clips_kept=20491, train_hours_kept=35.59)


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


def assert_training_safe(clip_names, episodes: frozenset) -> None:
    """Raise if any DailyMoth clip named for training belongs to an evaluation episode or day."""
    days = {day_of(e) for e in episodes}
    bad = [n for n in clip_names if episode_of(n) in episodes or day_of(episode_of(n)) in days]
    if bad:
        raise ValueError(f"{len(bad)} DailyMoth clips from val/test episodes in a training set (first: {bad[:3]})")


def check_expected(summary: dict) -> None:
    for k, v in EXPECTED.items():
        if summary[k] != v:
            raise ValueError(f"DailyMoth manifests differ from the stored ones: {k} {summary[k]}, expected {v}")
