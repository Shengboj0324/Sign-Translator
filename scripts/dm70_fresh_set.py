"""Fresh held-out sentence sets from DailyMoth-70h (rule DRAFT, not declared: ``reports/dm70_fresh_set_rule.md``), and the FLEURS-ASL
devtest unseen-signer stratum (report only). Text and metadata only: no instrument, no state, no extraction is read here.

**Sets** (``build``; each stored write-once under ``OUT_PREFIX/inputs/``):
- ``dm70-fresh-v1-test``: DailyMoth-70h ``test`` manifest rows, eligible (``eligible``), ordered by SHA-256(``dm70-fresh-v1|`` + clip),
  at most ``k`` per source video, the first ``N_TEST``. ``k`` is the smallest value up to ``K_MAX`` that supplies ``N_TEST``
  (``choose_k``), from the manifest alone; if none does, every eligible clip at ``K_MAX``.
- ``dm70-fresh-v1-dev``: the same on ``val``, salt ``dm70-fresh-v1|dev``, at most ``N_DEV``. Never ``train``.
- ``fleurs-devtest-fresh-v1`` (report only): FLEURS-ASL devtest clips whose text is in no G4 manifest record and in no excluded
  source, ordered by SHA-256(``fleurs-devtest-fresh-v1|`` + example id), all of them.

**Exclusions** (``exclusions``): a text is dropped if its normalised form (``round20_lib.text_key``) equals, or is a near-duplicate of,
any text of the pinned sources (``TEXT_SOURCES`` and ``READ_SETS``). Near-duplicate: within one token edit when both have at least 4
tokens (``one_edit_keys``), or word 5-gram Jaccard >= 0.8 (``NearIndex``). The sources cover every How2Sign record (r10: D20, C20, the
reserve, the 1,000 and the 300 without opening the reserve), the generator's YouTube text (r14b, r19), instrument v1's pretraining text
(the UWB YouTube-ASL translations), all of OpenASL, ASL STEM Wiki's manifest, the G4 manifest, FLORES dev and devtest (DM70 only), the
ASLLRP English pairs and every set an earlier declared read used. Texts are hashed to keys and never printed.

**Video checks** (``video_checks``): each DM70 source video's posting date must be on or after ``DATE_FLOOR`` (every YouTube video
the project trained on was uploaded on or before 2022-01-05), and a source id that is a YouTube id must be in no YouTube-ASL,
YouTube-SL-25, OpenASL or project manifest list. The clip-name pattern that gives the source video and its date
(``SOURCE_VIDEO_RE``, ``DATE_RE``) is fixed in the rule after the manifests are stored and **before** any set is built; until then
``build`` refuses.

    python scripts/dm70_fresh_set.py build --store r2 [--upload]      # refuses while any pin reads PENDING
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PENDING = "PENDING"
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
R20 = f"{O}/round20"
OUT_PREFIX = f"{R20}/dm70-fresh-v1"
DM70 = "acquisition/2026-10-17-v1/dailymoth-70h-v1"
#: the DM70 MANIFEST.json, pinned after acquisition (scripts/acquire_dm70.py)
DM70_MANIFEST = (f"{DM70}/MANIFEST.json", "3e5136e0a1c8712f69b7a3b9b1d8c4bb46bb75f7e2b38692205124e52a27608f")   # written 2026-12-29; 6,980 objects, verify 0 bad
DM70_SPLIT_TSV = {s: f"{DM70}/manifests/dailymoth-70h/manifests/{s}.tsv" for s in ("test", "val")}   # as stored 2026-12-28
#: Clip names (stored manifests, 2026-12-28): ``<7-digit global index>-<source video>.mp4``; the source video is the episode's
#: posting date ``Y.M.D`` with an optional segment suffix (``_d``, ``_top``, ``_political``, ...), e.g. ``0000006-2022.6.14.mp4``.
#: Every val/test name matches (val 2,789 / 278 videos, test 4,185 / 278 videos, the same 278 videos; dated 2022-02-01 to
#: 2023-04-27); train holds those videos too (nothing trains on DM70).
SOURCE_VIDEO_RE: str | None = r"^\d{7}-(?P<video>\d{4}\.\d{1,2}\.\d{1,2}(?:_[A-Za-z0-9]+)*)\.mp4$"
DATE_RE: str | None = r"^(?P<y>\d{4})\.(?P<m>\d{1,2})\.(?P<d>\d{1,2})(?:_|$)"

SALT_TEST, SALT_DEV, SALT_FLEURS = "dm70-fresh-v1", "dm70-fresh-v1|dev", "fleurs-devtest-fresh-v1"
N_TEST, N_DEV, K_MAX = 2000, 1000, 20
MIN_TOKENS, MAX_TOKENS = 3, 40
MIN_SECONDS, MAX_SECONDS = 1.0, 20.0
NEAR_MIN_TOKENS, JACCARD, SHINGLE = 4, 0.8, 5
DATE_FLOOR = "20220201"
QUALITY_MIN_HAND_PRESENCE = 0.5       # applied after extraction, before any read (``draw(..., refused=...)``)

#: name -> ((key, sha256), format). Formats: json (every text-like value, any depth), csv-sentence, tsv-openasl, json-uwb, json-fleurs.
TEXT_SOURCES = {
    "r10": ((f"{O}/round10-mixed-v1/manifest.json", "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"), "json"),
    "r14b": ((f"{O}/round14b-mixed-v1/manifest.json", "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d"), "json"),
    "r19": ((f"{O}/round19-mixed-v1/manifest.json", "99508be68ce97d9696d74691718e852da82133bc3b8f12da3905af414ea0b6af"), "json"),
    "uwb-translations": (("acquisition/2026-10-17-v1/youtube-asl-uwb-keypoints-v1/YT.translations.all.json",
                          "8a8555c931465aa6c16fbce2791c5f154bd1868d5a4888a7d5009e3934973a4a"), "json"),
    "openasl": (("acquisition/2026-10-30-v1/openasl-v1/openasl-v1.0.tsv", "e7e1559bcef5ac77d2c14c2ccfc9db54516768e296235f266b3f4f96de459a40"),
                "tsv-openasl"),
    "stem": (("acquisition/2026-10-30-v1/asl-stem-wiki/asl-stem-wiki-v1/manifest.json",
              "f2571d8dd65985042f80dc57a938f9e1e206812eca03d6cce66324a022d78dc1"), "json"),
    "g4": (("acquisition/2026-10-30-v1/2m-flores-asl/2m-flores-asl-v1/manifest.json",
            "cd78068d37b2c3c321c5383ea4decbf015ba03ab1046df938c5f0fbc270bb6f9"), "json"),
    "flores-dev": (("acquisition/2026-10-30-v1/2m-flores-asl/files/data/dev/metadata.csv",
                    "6974542d7160d9c9f6fe9c08e90f07f69c2edf9f4b0651eefb37e6ae45263c96"), "csv-sentence"),
    "flores-devtest": (("acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/metadata.csv",
                        "c8f9ba9d3449ea620e7d99418b67a16007936e713d0a302e48ca4fa1ffc9b393"), "csv-sentence"),
    "asllrp-english": (("acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/english-gloss-v1/pairs.json",
                        "91c9f83f8b43252c488181682a7ad4b54a0c5721dbe08194e6ad56c8595390ce"), "json"),
}
#: every sentence set an earlier declared read used (texts; the same pins those reads hold). C20 and the rater draw are opened for
#: their texts only, hashed to keys, never printed.
READ_SETS = {
    "d20": (f"{R20}/d20.json", "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"),
    "c20": (f"{R20}/c20.json", "24ac16f220139365af2bc7a62e7555ab88d13e9adb9b0a5f078c8b4107f72956"),
    "rater-draw": (f"{R20}/rater-read-1/w14b-n16-predicted/index.json", "1fec2287838e34392b9c11ff821b1ccc76ac55f70c9b7e86fa75a4f97af34d06"),
    "stacked-set": (f"{R20}/stacked-read/inputs/fresh-set.json", "ffc1449c139b01f176669b791df353e81302ad9a86c601e2145c151d92c8a6c2"),
    "modality-set": (f"{R20}/modality-read/inputs/fresh-set.json", "e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0"),
    "timed-natural": (f"{R20}/timed-vocab-read/inputs/fresh-set.json", "790dc77ddc9eb8c08124e4aa32d7278bbf7248f6e1193ac6c14c2a6aa349ceca"),
    "timed-changed": (f"{R20}/timed-vocab-read/inputs/changed-set.json", "8620e2220ba760f2146d6678625ba682622d8aae6b8acc3b7b8bf16f470aabb6"),
    "tstar-natural": (f"{R20}/timing-floor-cap-read/inputs/fresh-set.json", "6c94f80068d83d05c272919298aec170b53b777e678d1266258bbb4bfc592a23"),
    "tstar-changed": (f"{R20}/timing-floor-cap-read/inputs/changed-set.json", "ce33751d86829b83427c7a355b2dfd4a0f9b616362923ed7835bddc644f77d18"),
    "tstar-capped": (f"{R20}/timing-floor-cap-read/inputs/capped-set.json", "3344a1fbd25e413b9e6bbd44feff5c4fac4617e2d0081845bae3282748fba6a4"),
    "mp-natural": (f"{R20}/meaning-pack-read/inputs/fresh-set.json", "abbb551103caff91192c743759bea9251662bc0c705267f1f9f94eadc5931703"),
    "mp-changed": (f"{R20}/meaning-pack-read/inputs/changed-set.json", "600f175be4bda8e3fec203d1aa8eb1107a005dcb2128ed579f27167c5e89c1ee"),
    "mp-names": (f"{R20}/meaning-pack-read/inputs/names-set.json", "11fa2a4f1f7cf55a9eeb46576bea6cf3b8ff40004d95570c7e125338a768ad5b"),
    "mp-clock": (f"{R20}/meaning-pack-read/inputs/clock-set.json", "56db9a10c40c0de04a477be9655b3f9864f9df533044add10aea01deab51c2e9"),
    "lexical-miss": (f"{R20}/lexical-miss-read/inputs/fresh-set.json", "91267fa2d743ecf56fc61734c7f94efe21484bd489230163ec0471d1244ec3f3"),
    "lexical-miss-confirm": (f"{R20}/lexical-miss-confirm/inputs/fresh-set.json", "f0b43dabe8a27073a27c80e55d7082d12752011c66e7806266e892efb5300d31"),
}
#: video-id lists (DM70 source ids that look like YouTube ids must be in none of them)
VIDEO_SOURCES = {
    "youtube-asl": (f"{O}/youtube_asl_video_ids.txt", "ca5622737279afc33b1f9ddfa585b5e8bd284f1be458c461e10887b03e519191"),
    "youtube-sl-25": ("acquisition/2026-10-30-v1/youtube-sl-25/youtube-sl-25-metadata.csv", "79e8d2c35b0d3ed31b7e3c32348a1ce64513ca0ef217d7c1cbbd6b14410e7f08"),
    "openasl": TEXT_SOURCES["openasl"][0], "r10": TEXT_SOURCES["r10"][0], "r14b": TEXT_SOURCES["r14b"][0], "r19": TEXT_SOURCES["r19"][0],
}
FLEURS_META = ("acquisition/2026-10-17-v1/fleurs-asl-v1/metadata.json", "d9eeeffacf24e6c20ad1f01629a70225158ef5a67df17348bc49d667eedda1c6")
FLEURS_EXPECTED = {"texts": 332, "clips": 448}          # counted 2026-12-28 against the G4 manifest only (reports/research/fresh_eval_set_plan.md)
TEXT_FIELDS = ("text", "translation", "english", "sentence", "eng", "raw-text", "caption")
YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_REFUSED_WORDS = ("reserve", "how2sign_test", "how2sign_realigned_test", "test_rgb", "test_raw", "/c00")


# ---- text --------------------------------------------------------------------------------------------------------------------------

def text_key(text) -> str:
    from round20_lib import text_key as tk
    return tk(text)


def json_texts(raw: bytes) -> set:
    """Every normalised value of a text-like field (``TEXT_FIELDS``) at any depth of a JSON document."""
    out = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in TEXT_FIELDS and isinstance(v, str):
                    out.add(text_key(v))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(json.loads(raw))
    return out - {""}


def source_texts(raw: bytes, fmt: str) -> set:
    if fmt == "json":
        return json_texts(raw)
    if fmt == "csv-sentence":
        return {text_key(r["sentence"]) for r in csv.DictReader(io.StringIO(raw.decode("utf-8")))} - {""}
    if fmt == "tsv-openasl":
        rows = csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)
        return {text_key(r["raw-text"]) for r in rows} - {""}
    raise ValueError(fmt)


def one_edit_keys(tokens: tuple) -> set:
    """Deletion neighbourhood: two token sequences within one substitution, insertion or deletion share a key."""
    return {tokens} | {tokens[:i] + tokens[i + 1:] for i in range(len(tokens))}


def shingles(tokens: tuple, n: int = SHINGLE) -> set:
    return {tokens[i:i + n] for i in range(len(tokens) - n + 1)}


class NearIndex:
    """Exact keys, one-edit keys (both texts >= ``NEAR_MIN_TOKENS`` tokens) and 5-gram Jaccard >= ``JACCARD``."""

    def __init__(self, keys) -> None:
        self.exact, self.edit, self.post, self.sh = set(), set(), collections.defaultdict(list), []
        for k in keys:
            self.add(k)

    def add(self, key: str) -> None:
        self.exact.add(key)
        t = tuple(key.split())
        if len(t) >= NEAR_MIN_TOKENS:
            self.edit |= one_edit_keys(t)
        s = shingles(t)
        if s:
            i = len(self.sh)
            self.sh.append(s)
            for g in s:
                self.post[g].append(i)

    def match(self, key: str) -> str | None:
        """'exact', 'one-edit', 'jaccard' or None."""
        if key in self.exact:
            return "exact"
        t = tuple(key.split())
        if len(t) >= NEAR_MIN_TOKENS and one_edit_keys(t) & self.edit:
            return "one-edit"
        s = shingles(t)
        if s:
            hits = collections.Counter(i for g in s for i in self.post.get(g, ()))
            for i, inter in hits.items():
                if inter / len(s | self.sh[i]) >= JACCARD:
                    return "jaccard"
        return None


# ---- the store ---------------------------------------------------------------------------------------------------------------------

def allowed_read(key: str) -> bool:
    if any(w in key.lower() for w in _REFUSED_WORDS):
        return False
    pins = {p[0] for p, _ in TEXT_SOURCES.values()} | {p[0] for p in READ_SETS.values()} | {p[0] for p in VIDEO_SOURCES.values()}
    return key in pins or key == FLEURS_META[0] or key.startswith(f"{DM70}/manifests/") or key == DM70_MANIFEST[0] \
        or key.startswith(f"{OUT_PREFIX}/")


class GuardedStore:
    """Reads only the pins, the DM70 manifests and this prefix (never a clip, state, draw, cache or verdict); writes write-once
    under ``OUT_PREFIX`` only."""

    def __init__(self, store) -> None:
        self._s = store

    def get(self, key: str) -> bytes:
        if not allowed_read(key):
            raise SystemExit(f"{key}: not readable by the fresh-set builder")
        return self._s.get(key)

    def exists(self, key: str) -> bool:
        return allowed_read(key) and self._s.exists(key)

    def put(self, key: str, payload: bytes) -> str:
        if not key.startswith(f"{OUT_PREFIX}/"):
            raise SystemExit(f"{key}: writes go under {OUT_PREFIX}/ only")
        if self._s.exists(key):
            if hashlib.sha256(self._s.get(key)).hexdigest() != hashlib.sha256(payload).hexdigest():
                raise SystemExit(f"{key}: already stored with other bytes (write-once)")
            return hashlib.sha256(payload).hexdigest()
        return self._s.put(key, payload)


def pinned(store, pin: tuple[str, str]) -> bytes:
    if pin[1] == PENDING:
        raise SystemExit(f"{pin[0]}: pin PENDING; the rule fixes it before any build")
    raw = store.get(pin[0])
    got = hashlib.sha256(raw).hexdigest()
    if got != pin[1]:
        raise SystemExit(f"{pin[0]}: SHA-256 {got}, not the pinned {pin[1]}")
    return raw


def exclusions(store, *, flores: bool = True) -> dict[str, set]:
    """{source: normalised texts}. Each source must yield at least one text."""
    out = {}
    for name, (pin, fmt) in TEXT_SOURCES.items():
        if not flores and name.startswith("flores"):
            continue
        out[name] = source_texts(pinned(store, pin), fmt)
    for name, pin in READ_SETS.items():
        out[name] = json_texts(pinned(store, pin))
    empty = [k for k, v in out.items() if not v]
    if empty:
        raise SystemExit(f"exclusion sources with no text: {empty}")
    return out


def video_id_sets(store) -> dict[str, set]:
    out = {}
    for name, pin in VIDEO_SOURCES.items():
        raw = pinned(store, pin).decode("utf-8", "replace")
        if name == "youtube-asl":
            out[name] = set(raw.split())
        elif name == "youtube-sl-25":
            out[name] = {line.split(",")[0] for line in raw.splitlines() if line.strip()}
        elif name == "openasl":
            out[name] = {r["yid"] for r in csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE)}
        else:
            out[name] = set(re.findall(r'"video_id":\s*"([A-Za-z0-9_-]{11})"', raw))
    return out


# ---- DM70 rows, eligibility, draw -----------------------------------------------------------------------------------------------

def dm70_rows(raw: bytes, split: str, source_re: str | None = SOURCE_VIDEO_RE) -> list[dict]:
    """Split TSV rows -> [{clip, video, text, seconds, split}] in manifest order. The stored split files have no header and three
    columns (``video_name``, ``duration``, ``caption``); a ``video_name`` header line, if present, is skipped."""
    if source_re is None:
        raise SystemExit("SOURCE_VIDEO_RE is PENDING: the rule fixes the clip-name pattern before any build")
    from acquire_dm70 import split_rows
    pat = re.compile(source_re)
    out = []
    for r in split_rows(raw):
        m = pat.match(r["video_name"])
        if not m:
            raise SystemExit(f"clip name {r['video_name']!r} does not match SOURCE_VIDEO_RE")
        out.append(dict(clip=r["video_name"], video=m.group("video"), text=r["caption"], seconds=float(r["duration"]), split=split))
    return out


def eligible(rows: list[dict], index: NearIndex) -> tuple[list[dict], dict]:
    """Non-empty; first of each normalised text; not excluded (exact or near); 3-40 tokens; 1-20 s. Counts per reason."""
    counts = collections.Counter(rows=len(rows))
    seen, kept = set(), []
    for r in rows:
        k = text_key(r["text"])
        if not k:
            counts["empty"] += 1
            continue
        if k in seen:
            counts["repeated"] += 1
            continue
        seen.add(k)
        why = index.match(k)
        if why:
            counts[f"excluded_{why}"] += 1
            continue
        n = len(k.split())
        if not MIN_TOKENS <= n <= MAX_TOKENS:
            counts["tokens"] += 1
            continue
        if not MIN_SECONDS <= r["seconds"] <= MAX_SECONDS:
            counts["seconds"] += 1
            continue
        kept.append(dict(r, key=k))
    counts["eligible"] = len(kept)
    return kept, dict(counts)


def order(rows: list[dict], salt: str, field: str = "clip") -> list[dict]:
    return sorted(rows, key=lambda r: hashlib.sha256(f"{salt}|{r[field]}".encode()).hexdigest())


def draw(rows: list[dict], n: int, k: int, salt: str, refused: frozenset = frozenset()) -> list[dict]:
    """The first ``n`` in hashed order with at most ``k`` per video; ``refused`` clips (failed the quality filter) are skipped and
    replaced by the next in order."""
    per, out = collections.Counter(), []
    for r in order(rows, salt):
        if r["clip"] in refused or per[r["video"]] >= k:
            continue
        per[r["video"]] += 1
        out.append(r)
        if len(out) == n:
            break
    return out


def choose_k(rows: list[dict], n: int, k_max: int = K_MAX) -> int:
    """The smallest k <= k_max whose cap supplies n (from per-video counts alone); else k_max."""
    per = collections.Counter(r["video"] for r in rows)
    for k in range(1, k_max + 1):
        if sum(min(c, k) for c in per.values()) >= n:
            return k
    return k_max


def video_date(video: str, date_re: str | None = DATE_RE) -> str:
    """YYYYMMDD from a source video name: groups ``y``, ``m``, ``d`` (or one ``date`` group already in that form)."""
    if date_re is None:
        raise SystemExit("DATE_RE is PENDING: the rule fixes how a source video's posting date is read")
    m = re.search(date_re, video)
    if not m:
        raise SystemExit(f"no posting date in source video {video!r}")
    g = m.groupdict()
    if g.get("y"):
        return f"{int(g['y']):04d}{int(g['m']):02d}{int(g['d']):02d}"
    return g["date"]


def video_checks(chosen: list[dict], id_sets: dict[str, set], date_re: str | None = DATE_RE) -> dict:
    """Refuses a drawn clip whose source video predates ``DATE_FLOOR`` or is a YouTube id in any listed source."""
    early = sorted({r["video"] for r in chosen if video_date(r["video"], date_re) < DATE_FLOOR})
    hits = {name: sorted({r["video"] for r in chosen if YOUTUBE_ID.match(r["video"]) and r["video"] in ids}) for name, ids in id_sets.items()}
    out = dict(videos=len({r["video"] for r in chosen}), before_floor=len(early), youtube_id_hits={k: len(v) for k, v in hits.items()})
    if early or any(hits.values()):
        raise SystemExit(f"video check failed: {out}")
    return out


#: complete-sentence caption (report-only stratum): an optional opening quote or bracket, then a capital or digit; a final . ! or ?,
#: optionally followed by a closing quote or bracket. Measured on the stored captions: 642 of 4,185 test, 450 of 2,789 val.
COMPLETE_SENTENCE = (re.compile(r"^[\"\u201c\u2018'(]?[A-Z0-9]"), re.compile(r"[.!?][\"\u201d\u2019')]?$"))


def complete_sentence(text: str) -> bool:
    t = (text or "").strip()
    return bool(COMPLETE_SENTENCE[0].match(t) and COMPLETE_SENTENCE[1].search(t))


def mark_complete(chosen: list[dict]) -> tuple[list[dict], dict]:
    """Flags each drawn record ``complete_sentence`` (the report-only stratum is the flagged subset of the drawn set; it is not
    drawn separately and changes no draw)."""
    out = [dict(r, complete_sentence=complete_sentence(r["text"])) for r in chosen]
    n = sum(r["complete_sentence"] for r in out)
    return out, dict(complete_sentence=n, complete_sentence_videos=len({r["video"] for r in out if r["complete_sentence"]}))


# ---- FLEURS-ASL devtest stratum (report only) ---------------------------------------------------------------------------------------

def fleurs_stratum(meta: list[dict], index: NearIndex, g4_texts: set) -> tuple[list[dict], dict]:
    """FLEURS-ASL devtest clips whose text is not a G4 text and not excluded by ``index`` (which must not hold FLORES devtest, whose
    texts these are). All of them, in hashed order."""
    counts = collections.Counter()
    kept = []
    for r in meta:
        if not r["example_id"].startswith("devtest_"):
            continue
        counts["devtest_clips"] += 1
        k = text_key(r["eng"])
        if k in g4_texts:
            counts["g4_read"] += 1
            continue
        if index.match(k):
            counts["excluded"] += 1
            continue
        kept.append(dict(id=r["example_id"], text=r["eng"], key=k, signer=r["signer"], document=r["document_id"], video=r["video_name"],
                         start=r["start_time_sec"], end=r["end_time_sec"], fs_terms=len(r["fs_terms"])))
    kept = order(kept, SALT_FLEURS, field="id")
    counts.update(clips=len(kept), texts=len({r["key"] for r in kept}), signers=len({r["signer"] for r in kept}))
    return kept, dict(counts)


# ---- payloads and build ------------------------------------------------------------------------------------------------------------

def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False).encode()


def payload(name: str, chosen: list[dict], counts: dict, k: int | None, extra: dict) -> dict:
    return dict(kind="sentence-set", set=name, source=extra.pop("source"), licence=extra.pop("licence"), counts=counts, per_video_cap=k,
                sentences=len(chosen), videos=len({r.get("video") for r in chosen}),
                records=[{f: r[f] for f in r if f != "key"} for r in chosen], **extra)


def build(store, upload: bool = False, log=print) -> dict:
    """Both DM70 sets and the FLEURS stratum, from pinned inputs. Prints counts only."""
    m = json.loads(pinned(store, DM70_MANIFEST))
    shas = {o["key"]: o["sha256"] for o in m["objects"]}
    texts = exclusions(store)
    index = NearIndex(set().union(*texts.values()))
    ids = video_id_sets(store)
    out = {}
    for split, salt, n, name in (("test", SALT_TEST, N_TEST, "dm70-fresh-v1-test"), ("val", SALT_DEV, N_DEV, "dm70-fresh-v1-dev")):
        raw = pinned(store, (DM70_SPLIT_TSV[split], shas[DM70_SPLIT_TSV[split]]))
        rows, counts = eligible(dm70_rows(raw, split), index)
        k = choose_k(rows, n)
        chosen = draw(rows, n, k, salt)
        vc = video_checks(chosen, ids)
        chosen, cs = mark_complete(chosen)
        vc = dict(vc, **cs)
        out[name] = set_bytes(payload(name, chosen, dict(counts, **vc), k, dict(
            source="DailyMoth-70h unblurred clips (Meta SSVP-SLT)", licence="CC BY-NC 4.0; evaluation only", salt=salt,
            seen_signer=True, strata=dict(natural="every record (decision set)",
                                          complete_sentence="records with complete_sentence true: report only"),
            development_only=(split == "val"), pins=dict(dm70_manifest=DM70_MANIFEST[1], text={k2: p[1] for k2, (p, _) in TEXT_SOURCES.items()},
                                        read_sets={k2: p[1] for k2, p in READ_SETS.items()}))))
    fl_index = NearIndex(set().union(*(v for k2, v in texts.items() if k2 != "flores-devtest")))
    fl, fc = fleurs_stratum(json.loads(pinned(store, FLEURS_META)), fl_index, texts["g4"])
    out["fleurs-devtest-fresh-v1"] = set_bytes(payload("fleurs-devtest-fresh-v1", fl, fc, None, dict(
        source="FLEURS-ASL devtest (Google)", licence="CC BY-SA 4.0; evaluation only", salt=SALT_FLEURS, report_only=True,
        seen_signer=False, expected=FLEURS_EXPECTED,
        matches_expected=(fc.get("texts"), fc.get("clips")) == (FLEURS_EXPECTED["texts"], FLEURS_EXPECTED["clips"]))))
    for name, b in out.items():
        log(f"{name}: {json.loads(b)['sentences']} sentences, sha256 {hashlib.sha256(b).hexdigest()}")
        if upload:
            store.put(f"{OUT_PREFIX}/inputs/{name}.json", b)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("build",))
    p.add_argument("--store", default="r2")
    p.add_argument("--upload", action="store_true")
    a = p.parse_args(argv)
    from train_text_to_motion import make_store
    build(GuardedStore(make_store(a.store)), upload=a.upload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
