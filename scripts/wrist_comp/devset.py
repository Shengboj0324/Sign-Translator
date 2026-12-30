"""The wrist research's second development set (review B5: D20 is exhausted for selection).

**Material:** the L-confirm read's 2,216 OpenASL captions (`lexical-miss-confirm/inputs/fresh-set.json`, pinned `f0b43dab…`), read once
by that adoption read (verdict `70e997e4…`, final) and so spent as held-out material; OpenASL is the closest stored register to
DailyMoth (news, short captions, a seen host among its signers). RC0 v5's words and T* frames per caption are the read's own stored
entries (`inputs/entries.json`, `7bc9a6cc…`, form R+P+L), and its word draws are stored: the stacked, timed and L-confirm caches of
draws 201–232. **Draws 217–220 only**: draws 201–216 belong to the next declared read on `dm70-fresh-v1-test` (the held fresh
baseline's) and 221–228 to the DRAFT read's stage A, and no selection here touches them.

**Subset:** videos ordered by SHA-256("wrist-dev-v1:" + video id); captions with R+P+L words taken video by video, in set order,
until at least ``N`` captions; videos are the clusters. Fixed before any read of this material.

Nothing here opens the DM70 sets, C20, the reserve, rater draws, How2Sign test or c00.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
SET = (f"{R20}/lexical-miss-confirm/inputs/fresh-set.json", "f0b43dabe8a27073a27c80e55d7082d12752011c66e7806266e892efb5300d31")
ENTRIES = (f"{R20}/lexical-miss-confirm/inputs/entries.json", "7bc9a6cccfb2332abb5bbc7e48f0efee4d70fab33ac3f2da12682ac01a5cf65f")
DEV_DRAWS = (217, 218, 219, 220)          # 221-228 are the DRAFT read's stage A draws (stage_guard.py); 229-232 unused
RESERVED_DRAWS = tuple(range(201, 217))       # the next declared DM70 read's (fresh baseline rule section 6)
SALT = "wrist-dev-v1:"
FORM = "R+P+L"


def pinned(store, ref) -> bytes:
    raw = store.get(ref[0])
    if hashlib.sha256(raw).hexdigest() != ref[1]:
        raise SystemExit(f"{ref[0]} differs from its pin")
    return raw


def subset(store, n: int) -> list[dict]:
    """[{i, id, text, video, words, frames}] in subset order (module docstring)."""
    recs = json.loads(pinned(store, SET))["records"]
    ent = json.loads(pinned(store, ENTRIES))["sentences"]
    if len(recs) != len(ent):
        raise SystemExit("set and entries differ in length")
    by_video = {}
    for i, (r, e) in enumerate(zip(recs, ent)):
        f = e["forms"][FORM]
        if any(g is not None for g in f["groups"]):
            raise SystemExit("a spelled word in R+P+L")
        by_video.setdefault(r["video"], []).append(dict(i=i, id=r["id"], text=r["text"], video=r["video"], words=list(f["words"]),
                                                        frames=int(f["frames"])))
    order = sorted(by_video, key=lambda v: hashlib.sha256((SALT + v).encode()).hexdigest())
    out = []
    for v in order:
        out += [x for x in by_video[v] if x["words"]]
        if len(out) >= n:
            break
    return out


def draw_words(store, draw: int) -> tuple[dict, dict]:
    """({entry: (state key, sha)}, {part: index SHA-256}) of one dev draw: the stacked, timed and L-confirm cache parts, best of 16."""
    if draw not in DEV_DRAWS:
        raise SystemExit(f"draw {draw} is not a development draw ({DEV_DRAWS[0]}-{DEV_DRAWS[-1]})")
    import timed_vocab_read as TV
    import timing_floor_cap_read as TFC
    parts = {"stacked": f"{R20}/stacked-read/caches/draw{draw}/index.json", "timed": TFC.timed_key(draw),
             "lconfirm": TV.complete_extra(store, draw, f"{R20}/lexical-miss-confirm")}
    words, shas = {}, {}
    for part, key in parts.items():
        if key is None:
            raise SystemExit(f"draw {draw}: no {part} cache")
        raw = store.get(key)
        shas[part] = hashlib.sha256(raw).hexdigest()
        if part == "timed" and shas[part] != TFC.TIMED_CACHES[draw]:
            raise SystemExit(f"draw {draw}: the timed cache is not the pinned one")
        for row in json.loads(raw)["entries"]:
            pick = row["chosen"]["16"]
            old = words.get(row["entry"])
            if old is not None and old != (pick["state_key"], pick["state_sha256"]):
                raise SystemExit(f"{row['entry']}: two caches hold different words")
            words[row["entry"]] = (pick["state_key"], pick["state_sha256"])
    return words, shas


def derangement(texts: list[str]) -> list[int]:
    """Partner of each sentence for the deranged reference and the next-sentence spotting control: the next sentence in subset order
    whose text differs (wrapping)."""
    n = len(texts)
    out = []
    for i in range(n):
        j = (i + 1) % n
        while texts[j] == texts[i] and j != i:
            j = (j + 1) % n
        if j == i:
            raise SystemExit("every text is the same")
        out.append(j)
    return out
