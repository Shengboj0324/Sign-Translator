"""Fresh held-out sentence sets from DailyMoth-70h (rule declared 2026-12-29 12:38 UTC: ``reports/dm70_fresh_set_rule.md``), and the FLEURS-ASL
devtest unseen-signer stratum (report only). Text and metadata only: no instrument, no state, no extraction is read here.

**Claim** these sets support: fresh text; fresh videos posted after every video the project's models trained on; a **seen host**;
dev and test **disjoint by ISO week** (so by day and episode too).

**Weeks** (``split_weeks``): DailyMoth val and test clips are pooled (6,974 clips, 278 episodes). Each ISO week of an episode's
broadcast day (``Y.M.D``, whatever its suffix) goes to test when the first 8 hex digits of SHA-256(``SALT_WEEKS`` | ``YYYY-Www``) read
below ``TEST_WEEK_SHARE`` of 2^32, else to dev. A continuing story rarely spans two weeks' broadcasts on different sides. On the
stored names: test 50 weeks, 228 days, 230 episodes, 5,733 clips; dev 12 weeks, 48 days, 48 episodes, 1,241 clips.

**Sets** (``build``; each stored write-once under ``OUT_PREFIX/inputs/``):
- ``dm70-fresh-v1-test`` (decision set): the test days' eligible clips (``eligible``), ordered by SHA-256(``SALT_TEST`` | clip), at most
  ``k`` per episode, **exactly** ``N_TEST`` or the build fails. ``k`` is the smallest value up to ``K_MAX`` that supplies ``N_TEST``
  from the eligible clips (``choose_k``), fixed before the quality filter. Clips refused by the hand-presence filter (``--refused``)
  are skipped and replaced by the next in the same order at the same ``k``. If refusals leave fewer than ``N_TEST``, ``k`` is raised
  by exactly one and the draw repeated in the same order, recorded step by step (``draw_exact``), until ``N_TEST`` or ``K_MAX``
  (then the build fails). ``k`` changes in no other way.
- ``dm70-fresh-v1-dev`` (development pool only): the same on the dev weeks, salt ``SALT_DEV``, at most ``N_DEV``. A dev text that is
  equal or near to any test-day eligible text is dropped from dev.
- ``complete_sentence`` (report only): a flag on the drawn records, never a draw.
- ``fleurs-devtest-fresh-v1`` (report only): FLEURS-ASL devtest clips whose text is in no G4 manifest record and not excluded by any
  source except FLORES devtest (whose texts these are), ordered by SHA-256(``SALT_FLEURS`` | example id).

**Exclusions** (``Matcher``): a caption is dropped when its normalised tokens (``round20_lib.text_key``) match any excluded text:
``exact``; ``one-edit`` (both at least 4 tokens and within one token deletion each of a common sequence: ``one_edit_keys``);
``jaccard`` (word 5-gram Jaccard >= 0.8); ``containment`` (caption >= 6 tokens and >= 0.8 of its 5-grams in one source text).
Sources: ``TEXT_SOURCES`` (every How2Sign record via r10, r14b, r19, the UWB translations that pretrained v1, all of OpenASL, the STEM
manifest, the G4 manifest, FLORES dev and devtest, the ASLLRP English pairs), ``PUBLIC_READ_SETS`` (every set an earlier declared read
used, except the two below), **every DailyMoth train caption** (``dm70_train_texts``) and the **protected sets** C20 and the rater draw.

**Protected sets** are never read as text by ``build``. ``protect`` (run once) stores per-token keyed hashes of their texts
(HMAC-SHA-256 with a secret kept outside the repository; ``--secret-file``); ``build`` hashes each caption's tokens with the same secret
and runs every test above on hashed tokens. Reports give counts by reason only. (r10 still holds every How2Sign record, those included,
as every earlier read; it carries no set labels.)

**Video checks** (``video_checks``): every drawn episode is dated on or after ``DATE_FLOOR`` (all 2,922 YouTube videos the project
trained on were uploaded on or before 2022-01-05). The YouTube-id check is **vacuous for DailyMoth**: its episode names are dates,
never YouTube ids. Date disjointness is established only against the project's own training videos, not against the YouTube-ASL
videos the project never downloaded (instrument v1's UWB pretraining); text exclusion covers their captions.

    python scripts/dm70_fresh_set.py protect --store r2 --secret-file ~/.sign-translator-ops/dm70_protect.key [--upload]
    python scripts/dm70_fresh_set.py plan --store r2 --secret-file ... [--upload]     # clip order for scripts/dm70_extract.py
    python scripts/dm70_fresh_set.py build --store r2 --secret-file ... [--refused refused.json] [--upload]
    python scripts/dm70_fresh_set.py measure-index --store r2 [--skip r10]      # memory of the plaintext index (dry, no set)
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import hmac
import io
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PENDING = "PENDING"
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
R20 = f"{O}/round20"
OUT_PREFIX = f"{R20}/dm70-fresh-v1"
DM70 = "acquisition/2026-10-17-v1/dailymoth-70h-v1"
#: the DM70 MANIFEST.json (scripts/acquire_dm70.py), written 2026-12-29: 6,980 objects, verify 0 bad
DM70_MANIFEST = (f"{DM70}/MANIFEST.json", "3e5136e0a1c8712f69b7a3b9b1d8c4bb46bb75f7e2b38692205124e52a27608f")
_DM70_TSV = f"{DM70}/manifests/dailymoth-70h/manifests"
DM70_SPLIT_TSV = {s: f"{_DM70_TSV}/{s}.tsv" for s in ("test", "val")}
#: DailyMoth captions outside val/test (exclusion source): train.tsv; manifest.tsv and srt_data.tsv minus the val/test captions
DM70_TRAIN_TSV = {s: f"{_DM70_TSV}/{s}.tsv" for s in ("train", "manifest", "srt_data")}
#: Clip names: ``<7-digit global index>-<episode>.mp4``; the episode is the posting date ``Y.M.D`` with an optional suffix (``_d``, ...)
SOURCE_VIDEO_RE = r"^\d{7}-(?P<video>\d{4}\.\d{1,2}\.\d{1,2}(?:_[A-Za-z0-9]+)*)\.mp4$"
DATE_RE = r"^(?P<y>\d{4})\.(?P<m>\d{1,2})\.(?P<d>\d{1,2})(?:_|$)"

SALT_WEEKS, TEST_WEEK_SHARE = "dm70-fresh-v1|weeks", 0.8
SALT_TEST, SALT_DEV, SALT_FLEURS = "dm70-fresh-v1", "dm70-fresh-v1|dev", "fleurs-devtest-fresh-v1"
N_TEST, N_DEV, K_MAX = 2000, 1000, 20
MIN_TOKENS, MAX_TOKENS = 3, 40
MIN_SECONDS, MAX_SECONDS = 1.0, 20.0
NEAR_MIN_TOKENS, JACCARD, SHINGLE = 4, 0.8, 5
CONTAIN, CONTAIN_MIN_TOKENS = 0.8, 6
DATE_FLOOR = "20220201"
QUALITY_MIN_HAND_PRESENCE = 0.5       # the extraction filter behind ``--refused`` (applied outside this script, before any read)

#: name -> ((key, sha256), format)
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
#: every set an earlier declared read used, read as text (the same pins those reads hold)
PUBLIC_READ_SETS = {
    "d20": (f"{R20}/d20.json", "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"),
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
#: protected sets: their text is read only by ``protect``, which stores per-token keyed hashes; ``build`` reads only those copies
PROTECTED_SETS = {
    "c20": (f"{R20}/c20.json", "24ac16f220139365af2bc7a62e7555ab88d13e9adb9b0a5f078c8b4107f72956"),
    "rater-draw": (f"{R20}/rater-read-1/w14b-n16-predicted/index.json", "1fec2287838e34392b9c11ff821b1ccc76ac55f70c9b7e86fa75a4f97af34d06"),
}
#: the hashed copies, stored by ``protect --upload`` on 2026-12-29 (c20: 997 texts; rater-draw: 260 texts)
PROTECTED_COPIES = {
    "c20": (f"{OUT_PREFIX}/protected/c20.json", "8a83f2052f4808cab59955e4e745a6232745e34af440fb663f50e37958fd2500"),
    "rater-draw": (f"{OUT_PREFIX}/protected/rater-draw.json", "3a341b6d0e8c9f23e7053ecc8168a5d9d1a05223a230b73d592d2980adef8059"),
}
#: video-id lists (the YouTube-id check, vacuous for DailyMoth's date-named episodes, kept as a guard)
VIDEO_SOURCES = {
    "youtube-asl": (f"{O}/youtube_asl_video_ids.txt", "ca5622737279afc33b1f9ddfa585b5e8bd284f1be458c461e10887b03e519191"),
    "youtube-sl-25": ("acquisition/2026-10-30-v1/youtube-sl-25/youtube-sl-25-metadata.csv", "79e8d2c35b0d3ed31b7e3c32348a1ce64513ca0ef217d7c1cbbd6b14410e7f08"),
    "openasl": TEXT_SOURCES["openasl"][0], "r10": TEXT_SOURCES["r10"][0], "r14b": TEXT_SOURCES["r14b"][0], "r19": TEXT_SOURCES["r19"][0],
}
#: the final sets, built from the extraction's refused.json (empty) and uploaded write-once on 2026-12-29 (code 9820fbd)
FINAL_SETS = {
    "dm70-fresh-v1-test": (f"{OUT_PREFIX}/inputs/dm70-fresh-v1-test.json", "e637ff87e81946c31630fd0ca0d0fb926396be580b8613a27a999fc935e7e369"),
    "dm70-fresh-v1-dev": (f"{OUT_PREFIX}/inputs/dm70-fresh-v1-dev.json", "40af85a65c703633e087f5a99fbff59d7093bd0948c0e8cef7f12704a0c83737"),
    "fleurs-devtest-fresh-v1": (f"{OUT_PREFIX}/inputs/fleurs-devtest-fresh-v1.json", "95f3e82b4c1653d6ef380275d30319175f07f2dbac140ab11c0752d20bf2a951"),
}
EXTRACTION_DONE = (f"{OUT_PREFIX}/extraction/DONE.json", None)     # its test/dev list hashes equal the final sets' (checked at upload)
PLAN_KEY = f"{OUT_PREFIX}/extraction/plan.json"      # written once by ``plan --upload``; read by scripts/dm70_extract.py
FLEURS_META = ("acquisition/2026-10-17-v1/fleurs-asl-v1/metadata.json", "d9eeeffacf24e6c20ad1f01629a70225158ef5a67df17348bc49d667eedda1c6")
FLEURS_EXPECTED = {"texts": 333, "clips": 450}   # 332 / 448 by the plan's count, plus FLEURS' shortened text of FLORES devtest id 32
                                                 # (outside G4; its English matches no 2M-Flores text, so the plan missed it)
TEXT_FIELDS = ("text", "translation", "english", "sentence", "eng", "raw-text", "caption")
YOUTUBE_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_REFUSED_WORDS = ("reserve", "how2sign_test", "how2sign_realigned_test", "test_rgb", "test_raw", "/c00")
KEY_ID_LABEL = b"dm70-fresh-v1|key-id"


# ---- text and near-duplicates -----------------------------------------------------------------------------------------------------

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
    """The sequence and its single-token deletions. Two sequences share a key when each is within one token deletion of a common
    sequence: one substitution, one insertion or deletion, an adjacent transposition, or a one-token shift at the two ends (for
    example ``x a b c`` and ``a b c y``). That is wider than one Levenshtein edit, by design (exclusion errs wide)."""
    return {tokens} | {tokens[:i] + tokens[i + 1:] for i in range(len(tokens))}


def shingles(tokens: tuple, n: int = SHINGLE) -> set:
    return {tokens[i:i + n] for i in range(len(tokens) - n + 1)}


class NearIndex:
    """Exact, one-edit, 5-gram Jaccard and 5-gram containment over token tuples (plain words or keyed hashes alike)."""

    def __init__(self, items=()) -> None:
        self.exact, self.edit, self.post, self.sh = set(), set(), collections.defaultdict(list), []
        for t in items:
            self.add(t)

    def add(self, tokens: tuple) -> None:
        tokens = tuple(tokens)
        self.exact.add(tokens)
        if len(tokens) >= NEAR_MIN_TOKENS:
            self.edit |= one_edit_keys(tokens)
        s = shingles(tokens)
        if s:
            i = len(self.sh)
            self.sh.append(s)
            for g in s:
                self.post[g].append(i)

    def match(self, tokens: tuple) -> str | None:
        """'exact', 'one-edit', 'jaccard', 'containment' or None."""
        tokens = tuple(tokens)
        if tokens in self.exact:
            return "exact"
        if len(tokens) >= NEAR_MIN_TOKENS and one_edit_keys(tokens) & self.edit:
            return "one-edit"
        s = shingles(tokens)
        if not s:
            return None
        hits = collections.Counter(i for g in s for i in self.post.get(g, ()))
        contained = False
        for i, inter in hits.items():
            if inter / len(s | self.sh[i]) >= JACCARD:
                return "jaccard"
            if len(tokens) >= CONTAIN_MIN_TOKENS and inter / len(s) >= CONTAIN:
                contained = True
        return "containment" if contained else None


def keyed_tokens(tokens, secret: bytes) -> tuple:
    return tuple(hmac.new(secret, t.encode(), hashlib.sha256).hexdigest()[:16] for t in tokens)


def key_id(secret: bytes) -> str:
    return hmac.new(secret, KEY_ID_LABEL, hashlib.sha256).hexdigest()[:16]


class Matcher:
    """Plain index over public texts plus an index over the protected sets' keyed-hash tokens. ``match(key)`` -> reason or None."""

    def __init__(self, plain: NearIndex, protected: NearIndex | None = None, secret: bytes | None = None) -> None:
        if (protected is None) != (secret is None):
            raise ValueError("a protected index needs its secret")
        self.plain, self.protected, self.secret = plain, protected, secret

    def match(self, key: str) -> str | None:
        t = tuple(key.split())
        why = self.plain.match(t)
        if why:
            return why
        if self.protected is not None:
            why = self.protected.match(keyed_tokens(t, self.secret))
            if why:
                return f"protected-{why}"
        return None


# ---- the store ---------------------------------------------------------------------------------------------------------------------

def _pin_keys() -> set:
    return ({p[0] for p, _ in TEXT_SOURCES.values()} | {p[0] for p in PUBLIC_READ_SETS.values()} | {p[0] for p in VIDEO_SOURCES.values()}
            | {FLEURS_META[0], DM70_MANIFEST[0]} | set(DM70_SPLIT_TSV.values()) | set(DM70_TRAIN_TSV.values()))


def allowed_read(key: str, mode: str = "build") -> bool:
    """``build``: the public pins, the DM70 manifests, the hashed copies and this prefix; never a protected set's text, a clip, a
    state, a draw, a cache or a verdict. ``protect``: only the protected sets' pins."""
    if mode == "protect":
        return key in {p[0] for p in PROTECTED_SETS.values()}
    if key in {p[0] for p in PROTECTED_SETS.values()}:
        return False
    if any(w in key.lower() for w in _REFUSED_WORDS):
        return False
    return key in _pin_keys() or key.startswith(f"{OUT_PREFIX}/")


class GuardedStore:
    """Reads by ``allowed_read`` for its mode; writes write-once under ``OUT_PREFIX`` only."""

    def __init__(self, store, mode: str = "build") -> None:
        self._s, self.mode = store, mode

    def get(self, key: str) -> bytes:
        if not allowed_read(key, self.mode):
            raise SystemExit(f"{key}: not readable by the fresh-set builder ({self.mode})")
        return self._s.get(key)

    def exists(self, key: str) -> bool:
        return (allowed_read(key, self.mode) or key.startswith(f"{OUT_PREFIX}/")) and self._s.exists(key)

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


def read_secret(path: str | Path) -> bytes:
    p = Path(path).expanduser().resolve()
    if ROOT.resolve() in p.parents:
        raise SystemExit("the protect secret must be kept outside the repository")
    secret = p.read_bytes().strip()
    if len(secret) < 32:
        raise SystemExit("the protect secret is shorter than 32 bytes")
    return secret


# ---- protected sets ----------------------------------------------------------------------------------------------------------------

def protect(store, secret: bytes, upload: bool = False, log=print) -> dict:
    """Per-token keyed hashes of the protected sets' normalised texts, sorted (no order, no other field). Prints counts only."""
    out = {}
    for name, pin in PROTECTED_SETS.items():
        texts = json_texts(pinned(store, pin))
        if not texts:
            raise SystemExit(f"protected set {name} has no text")
        hashed = sorted(list(keyed_tokens(t.split(), secret)) for t in texts)
        body = json.dumps(dict(kind="protected-keyed-tokens", set=name, source_sha256=pin[1], key_id=key_id(secret), texts=hashed),
                          sort_keys=True).encode()
        out[name] = body
        log(f"{name}: {len(hashed)} texts, sha256 {hashlib.sha256(body).hexdigest()}")
        if upload:
            store.put(PROTECTED_COPIES[name][0], body)
    return out


def protected_index(store, secret: bytes) -> tuple[NearIndex, dict]:
    idx, counts = NearIndex(), {}
    for name, pin in PROTECTED_COPIES.items():
        body = json.loads(pinned(store, pin))
        if body.get("key_id") != key_id(secret) or body.get("source_sha256") != PROTECTED_SETS[name][1]:
            raise SystemExit(f"{name}: hashed copy made with another secret or source")
        if not body["texts"]:
            raise SystemExit(f"protected set {name} has no text")
        for t in body["texts"]:
            idx.add(tuple(t))
        counts[name] = len(body["texts"])
    return idx, counts


# ---- public exclusions ---------------------------------------------------------------------------------------------------------------

def exclusions(store, skip=()) -> dict[str, set]:
    """{source: normalised texts} of ``TEXT_SOURCES`` and ``PUBLIC_READ_SETS``. Each source must yield at least one text."""
    out = {}
    for name, (pin, fmt) in TEXT_SOURCES.items():
        if name not in skip:
            out[name] = source_texts(pinned(store, pin), fmt)
    for name, pin in PUBLIC_READ_SETS.items():
        if name not in skip:
            out[name] = json_texts(pinned(store, pin))
    empty = sorted(k for k, v in out.items() if not v)
    if empty:
        raise SystemExit(f"exclusion sources with no text: {empty}")
    return out


def tsv_rows(raw: bytes, columns: int) -> list[list[str]]:
    rows = [r for r in csv.reader(io.StringIO(raw.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE) if r]
    if rows and rows[0][0] == "video_name":
        rows = rows[1:]
    if any(len(r) != columns for r in rows):
        raise SystemExit(f"a DailyMoth TSV row without {columns} columns")
    return rows


def dm70_train_texts(raws: dict[str, bytes], eval_rows: list[dict]) -> set:
    """Every DailyMoth caption outside val/test: train.tsv's; manifest.tsv's of clips not in val/test; srt_data.tsv's minus one
    occurrence per val/test caption (a multiset difference: a caption also said elsewhere stays excluded)."""
    eval_clips = {r["clip"] for r in eval_rows}
    out = {text_key(r[2]) for r in tsv_rows(raws["train"], 3)}
    out |= {text_key(r[2]) for r in tsv_rows(raws["manifest"], 3) if r[0] not in eval_clips}
    srt = collections.Counter(text_key(r[3]) for r in tsv_rows(raws["srt_data"], 4))
    srt.subtract(collections.Counter(text_key(r["text"]) for r in eval_rows))
    out |= {k for k, c in srt.items() if c > 0}
    out.discard("")
    if not out:
        raise SystemExit("no DailyMoth train caption")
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


# ---- DM70 rows, days, eligibility, draw ---------------------------------------------------------------------------------------------

def dm70_rows(raw: bytes, split: str, source_re: str = SOURCE_VIDEO_RE) -> list[dict]:
    """Split TSV rows -> [{clip, video, day, text, seconds, split}] in manifest order (no header; ``video_name, duration, caption``)."""
    from acquire_dm70 import split_rows
    pat = re.compile(source_re)
    out = []
    for r in split_rows(raw):
        m = pat.match(r["video_name"])
        if not m:
            raise SystemExit(f"clip name {r['video_name']!r} does not match SOURCE_VIDEO_RE")
        video = m.group("video")
        out.append(dict(clip=r["video_name"], video=video, day=video_date(video), text=r["caption"], seconds=float(r["duration"]),
                        split=split))
    return out


def video_date(video: str, date_re: str = DATE_RE) -> str:
    """YYYYMMDD from an episode name (groups ``y``, ``m``, ``d``)."""
    m = re.search(date_re, video)
    if not m:
        raise SystemExit(f"no posting date in episode {video!r}")
    return f"{int(m.group('y')):04d}{int(m.group('m')):02d}{int(m.group('d')):02d}"


def iso_week(day: str) -> str:
    """``YYYY-Www`` of a YYYYMMDD day."""
    import datetime
    y, w, _ = datetime.date(int(day[:4]), int(day[4:6]), int(day[6:])).isocalendar()
    return f"{y}-W{w:02d}"


def week_side(week: str, salt: str = SALT_WEEKS, share: float = TEST_WEEK_SHARE) -> str:
    h = int(hashlib.sha256(f"{salt}|{week}".encode()).hexdigest()[:8], 16)
    return "test" if h < share * 2 ** 32 else "dev"


def split_weeks(rows: list[dict]) -> dict[str, list[dict]]:
    out = {"test": [], "dev": []}
    for r in rows:
        out[week_side(iso_week(r["day"]))].append(dict(r, week=iso_week(r["day"])))
    return out


def split_stats(sides: dict[str, list[dict]]) -> dict:
    """Weeks, days, episodes, clips per side, and how many dev weeks have a test week right before or after."""
    import datetime
    out = {s: dict(weeks=len({r["week"] for r in rr}), days=len({r["day"] for r in rr}), episodes=len({r["video"] for r in rr}),
                   clips=len(rr)) for s, rr in sides.items()}
    monday = lambda w: datetime.date.fromisocalendar(int(w[:4]), int(w[6:]), 1)  # noqa: E731
    test_mondays = {monday(r["week"]) for r in sides["test"]}
    dev_weeks = {r["week"] for r in sides["dev"]}
    out["dev_weeks_with_adjacent_test_week"] = sum(1 for w in dev_weeks if {monday(w) - datetime.timedelta(7),
                                                                              monday(w) + datetime.timedelta(7)} & test_mondays)
    return out


def eligible(rows: list[dict], matcher: Matcher, also: NearIndex | None = None, also_reason: str = "in_test_pool") -> tuple[list, dict]:
    """Non-empty; first of each normalised text; not excluded (``matcher``; and not equal or near to ``also``, the test pool, for dev);
    3-40 tokens; 1-20 s. Counts per reason."""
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
        why = matcher.match(k)
        if why:
            counts[f"excluded_{why}"] += 1
            continue
        if also is not None and also.match(tuple(k.split())):
            counts[also_reason] += 1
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


def draw(rows: list[dict], n: int, k: int, salt: str, refused: frozenset = frozenset()) -> tuple[list[dict], dict]:
    """The first ``n`` in hashed order with at most ``k`` per episode; a ``refused`` clip is skipped (it does not use the episode's
    cap) and the next in order takes its place. Returns (records, {refused_skipped, refused_in_pool})."""
    per, out, skipped = collections.Counter(), [], 0
    for r in order(rows, salt):
        if per[r["video"]] >= k:
            continue
        if r["clip"] in refused:
            skipped += 1
            continue
        per[r["video"]] += 1
        out.append(r)
        if len(out) == n:
            break
    return out, dict(refused_skipped=skipped, refused_in_pool=len(refused & {r["clip"] for r in rows}))


def choose_k(rows: list[dict], n: int, k_max: int = K_MAX) -> tuple[int, bool]:
    """(the smallest k <= k_max whose cap supplies n from per-episode counts, fallback): fallback is True when none does (k_max)."""
    per = collections.Counter(r["video"] for r in rows)
    for k in range(1, k_max + 1):
        if sum(min(c, k) for c in per.values()) >= n:
            return k, False
    return k_max, True


def draw_exact(rows: list[dict], n: int, salt: str, refused: frozenset = frozenset(), k_max: int = K_MAX) -> tuple[list[dict], dict]:
    """Exactly ``n`` or SystemExit. ``k`` starts at ``choose_k`` on the rows before any refusal; if refusals leave fewer than ``n``,
    ``k`` is raised by exactly one and the draw repeated in the same hashed order, each step recorded, up to ``k_max``."""
    k, fallback = choose_k(rows, n, k_max)
    k0, steps = k, []
    chosen, st = draw(rows, n, k, salt, refused)
    while len(chosen) < n and k < k_max:
        steps.append(dict(from_k=k, to_k=k + 1, drawn_before=len(chosen)))
        k += 1
        chosen, st = draw(rows, n, k, salt, refused)
    if len(chosen) != n:
        raise SystemExit(f"test shortfall: {len(chosen)} of {n} at k={k} (initial k {k0}, fallback {fallback}, steps {steps}, {st})")
    return chosen, dict(st, k_initial=k0, k_final=k, k_fallback=fallback, k_raised=steps)


def video_checks(chosen: list[dict], id_sets: dict[str, set]) -> dict:
    """Every drawn episode dated on or after ``DATE_FLOOR``; an episode named like a YouTube id in no listed source (vacuous for
    DailyMoth: its episodes are named by date)."""
    early = sorted({r["video"] for r in chosen if video_date(r["video"]) < DATE_FLOOR})
    hits = {name: sorted({r["video"] for r in chosen if YOUTUBE_ID.match(r["video"]) and r["video"] in ids}) for name, ids in id_sets.items()}
    out = dict(videos=len({r["video"] for r in chosen}), days=len({r["day"] for r in chosen}), before_floor=len(early),
               youtube_id_check="vacuous: episodes are named by date", youtube_id_hits={k: len(v) for k, v in hits.items()})
    if early or any(hits.values()):
        raise SystemExit(f"video check failed: {out}")
    return out


# ---- the complete-sentence flag ------------------------------------------------------------------------------------------------------

COMPLETE_SENTENCE = (re.compile(r"^[\"\u201c\u2018'(]?[A-Z0-9]"), re.compile(r"[.!?][\"\u201d\u2019')]?$"))


def complete_sentence(text: str) -> bool:
    t = (text or "").strip()
    return bool(COMPLETE_SENTENCE[0].match(t) and COMPLETE_SENTENCE[1].search(t))


def mark_complete(chosen: list[dict]) -> tuple[list[dict], dict]:
    """Flags each drawn record ``complete_sentence`` (the report-only stratum is the flagged subset; it changes no draw)."""
    out = [dict(r, complete_sentence=complete_sentence(r["text"])) for r in chosen]
    n = sum(r["complete_sentence"] for r in out)
    return out, dict(complete_sentence=n, complete_sentence_videos=len({r["video"] for r in out if r["complete_sentence"]}))


# ---- FLEURS-ASL devtest stratum (report only) ---------------------------------------------------------------------------------------

def fleurs_stratum(meta: list[dict], matcher: Matcher, g4_texts: set) -> tuple[list[dict], dict]:
    """FLEURS-ASL devtest clips whose text is not a G4 text and not matched by ``matcher`` (built without FLORES devtest, whose texts
    these are). All of them, in hashed order."""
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
        why = matcher.match(k)
        if why:
            counts[f"excluded_{why}"] += 1
            continue
        kept.append(dict(id=r["example_id"], text=r["eng"], key=k, signer=r["signer"], document=r["document_id"], video=r["video_name"],
                         start=r["start_time_sec"], end=r["end_time_sec"], fs_terms=len(r["fs_terms"])))
    kept = order(kept, SALT_FLEURS, field="id")
    counts.update(clips=len(kept), texts=len({r["key"] for r in kept}), signers=len({r["signer"] for r in kept}))
    return kept, dict(counts)


# ---- payloads and build ------------------------------------------------------------------------------------------------------------

def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False).encode()


def code_identity() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts/dm70_fresh_set.py", "scripts/acquire_dm70.py"], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown (no git checkout: see code_sha256)", None
    return dict(code_commit=commit, code_dirty=dirty,
                code_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("scripts/dm70_fresh_set.py", "scripts/acquire_dm70.py")})


def payload(name: str, chosen: list[dict], counts: dict, extra: dict) -> dict:
    return dict(kind="sentence-set", set=name, counts=counts, sentences=len(chosen), videos=len({r.get("video") for r in chosen}),
                records=[{f: r[f] for f in r if f != "key"} for r in chosen], **extra)


def prepare(store, secret: bytes) -> dict:
    """Everything before the draw: the pooled rows, the week split, the exclusions, the eligible test and dev rows, the FLEURS
    stratum. Shared by ``build`` and ``extraction_plan`` (so both see exactly the same eligible rows)."""
    m = json.loads(pinned(store, DM70_MANIFEST))
    shas = {o["key"]: o["sha256"] for o in m["objects"]}
    rows = [r for s in ("val", "test") for r in dm70_rows(pinned(store, (DM70_SPLIT_TSV[s], shas[DM70_SPLIT_TSV[s]])), s)]
    train = dm70_train_texts({s: pinned(store, (k, shas[k])) for s, k in DM70_TRAIN_TSV.items()}, rows)
    texts = exclusions(store)
    texts["dm70-train"] = train
    prot, prot_counts = protected_index(store, secret)
    # One plain index (memory: 5.13 GB peak in the dry build of 2026-12-29): first without FLORES devtest for the FLEURS stratum
    # (whose texts those are), then FLORES devtest is added for DailyMoth.
    plain = NearIndex(tuple(t.split()) for name, v in texts.items() if name != "flores-devtest" for t in v)
    fl, fc = fleurs_stratum(json.loads(pinned(store, FLEURS_META)), Matcher(plain, prot, secret), texts["g4"])
    for t in texts["flores-devtest"]:
        plain.add(tuple(t.split()))
    matcher = Matcher(plain, prot, secret)
    sides = split_weeks(rows)
    if {r["week"] for r in sides["test"]} & {r["week"] for r in sides["dev"]}:
        raise SystemExit("a week on both sides")                      # cannot happen: week_side is a function of the week
    test_rows, test_counts = eligible(sides["test"], matcher)
    test_pool = NearIndex(tuple(r["key"].split()) for r in test_rows)
    dev_rows, dev_counts = eligible(sides["dev"], matcher, also=test_pool)
    return dict(sides=sides, sstats=split_stats(sides), texts=texts, prot_counts=prot_counts, fl=fl, fc=fc, test_rows=test_rows,
                test_counts=test_counts, dev_rows=dev_rows, dev_counts=dev_counts, clip_keys={o["clip"]: (o["key"], o["sha256"])
                                                                                               for o in m["objects"] if o.get("kind") == "clip"})


def extraction_plan(prep: dict) -> dict:
    """What the extraction job needs and nothing more: clip names and episodes in each set's own hashed order (every eligible row,
    so refusals can be replaced in order), the stored clip keys, and the FLEURS clips with their spans. No caption."""
    def ordered(rows, salt):
        return [[r["clip"], r["video"]] for r in order(rows, salt)]
    names = {r["clip"].rsplit(".", 1)[0] for r in prep["test_rows"] + prep["dev_rows"]}
    return dict(kind="dm70-fresh-v1-extraction-plan", n_test=N_TEST, n_dev=N_DEV, k_max=K_MAX, salt_test=SALT_TEST, salt_dev=SALT_DEV,
                min_hand_presence=QUALITY_MIN_HAND_PRESENCE, dm70_manifest=DM70_MANIFEST[1], fleurs_meta=FLEURS_META[1],
                test=ordered(prep["test_rows"], SALT_TEST), dev=ordered(prep["dev_rows"], SALT_DEV),
                clip_keys={c: list(v) for c, v in prep["clip_keys"].items() if c in names},
                fleurs=[dict(id=r["id"], video=r["video"], start=r["start"], end=r["end"]) for r in prep["fl"]], **code_identity())


def build(store, secret: bytes, refused: frozenset = frozenset(), upload: bool = False, log=print) -> dict:
    """Both DM70 sets and the FLEURS stratum from pinned inputs. Prints counts only. Fails unless the test set holds exactly N_TEST."""
    prep = prepare(store, secret)
    sides, sstats, texts, prot_counts, fl, fc = (prep[k] for k in ("sides", "sstats", "texts", "prot_counts", "fl", "fc"))
    test_rows, test_counts, dev_rows, dev_counts = (prep[k] for k in ("test_rows", "test_counts", "dev_rows", "dev_counts"))
    ids = video_id_sets(store)
    common = dict(source="DailyMoth-70h unblurred clips (Meta SSVP-SLT), val and test pooled, split by hashed ISO week",
                  licence="CC BY-NC 4.0; evaluation only", seen_signer=True, week_salt=SALT_WEEKS, test_week_share=TEST_WEEK_SHARE,
                  split=sstats, claim="fresh text; fresh videos posted after every current training video; seen host; dev and test "
                                       "disjoint by ISO week",
                  quality_filter=dict(min_hand_presence=QUALITY_MIN_HAND_PRESENCE, refused=len(refused)),
                  exclusion_sources={k: len(v) for k, v in texts.items()}, protected_sets=prot_counts,
                  pins=dict(dm70_manifest=DM70_MANIFEST[1], text={k: p[1] for k, (p, _) in TEXT_SOURCES.items()},
                            read_sets={k: p[1] for k, p in PUBLIC_READ_SETS.items()},
                            protected_copies={k: p[1] for k, p in PROTECTED_COPIES.items()}),
                  strata=dict(natural="every record (decision set)", complete_sentence="records with complete_sentence true: report only"),
                  **code_identity())
    out = {}
    chosen, rstats = draw_exact(test_rows, N_TEST, SALT_TEST, refused)
    chosen, cs = mark_complete(chosen)
    out["dm70-fresh-v1-test"] = payload("dm70-fresh-v1-test", chosen, dict(test_counts, **video_checks(chosen, ids), **cs, **rstats),
                                        dict(common, salt=SALT_TEST, per_video_cap=rstats["k_final"], k_fallback=rstats["k_fallback"],
                                             development_only=False, weeks=sorted({r["week"] for r in sides["test"]})))
    kd, fallback_d = choose_k(dev_rows, N_DEV)
    dchosen, dstats = draw(dev_rows, N_DEV, kd, SALT_DEV, refused)
    dchosen, dcs = mark_complete(dchosen)
    out["dm70-fresh-v1-dev"] = payload("dm70-fresh-v1-dev", dchosen, dict(dev_counts, **video_checks(dchosen, ids), **dcs, **dstats,
                                                                         shortfall=N_DEV - len(dchosen)),
                                       dict(common, salt=SALT_DEV, per_video_cap=kd, k_fallback=fallback_d, development_only=True,
                                            weeks=sorted({r["week"] for r in sides["dev"]})))
    out["fleurs-devtest-fresh-v1"] = payload("fleurs-devtest-fresh-v1", fl, fc, dict(
        source="FLEURS-ASL devtest (Google)", licence="CC BY-SA 4.0; evaluation only", salt=SALT_FLEURS, report_only=True,
        seen_signer=False, development_only=False, expected=FLEURS_EXPECTED,
        matches_expected=(fc.get("texts"), fc.get("clips")) == (FLEURS_EXPECTED["texts"], FLEURS_EXPECTED["clips"]), **code_identity()))
    result = {}
    for name, p in out.items():
        b = set_bytes(p)
        result[name] = b
        log(f"{name}: {p['sentences']} sentences, sha256 {hashlib.sha256(b).hexdigest()}")
        if upload:
            store.put(f"{OUT_PREFIX}/inputs/{name}.json", b)
    return result


def measure_index(store, skip=(), log=print) -> dict:
    """Dry: build the plaintext index over the public sources (no DM70 caption, no protected set) and report peak memory."""
    import resource
    import time
    t0 = time.monotonic()
    texts = exclusions(store, skip=skip)
    idx = NearIndex(tuple(t.split()) for v in texts.values() for t in v)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    out = dict(texts=sum(len(v) for v in texts.values()), edit_keys=len(idx.edit), shingle_keys=len(idx.post), peak_rss_gb=round(peak_gb, 2),
               seconds=round(time.monotonic() - t0), skipped=list(skip))
    log(json.dumps(out))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("protect", "plan", "build", "measure-index"))
    p.add_argument("--store", default="r2")
    p.add_argument("--secret-file")
    p.add_argument("--refused", help="JSON list of clip names refused by the hand-presence filter")
    p.add_argument("--skip", nargs="*", default=[])
    p.add_argument("--upload", action="store_true")
    a = p.parse_args(argv)
    from train_text_to_motion import make_store
    raw = make_store(a.store)
    if a.command == "measure-index":
        measure_index(GuardedStore(raw), skip=a.skip)
        return 0
    if not a.secret_file:
        raise SystemExit("--secret-file is required")
    secret = read_secret(a.secret_file)
    if a.command == "protect":
        protect(GuardedStore(raw, "protect"), secret, upload=a.upload)   # reads only the protected pins; writes under this prefix
        return 0
    if a.command == "plan":
        body = set_bytes(extraction_plan(prepare(GuardedStore(raw), secret)))
        plan = json.loads(body)
        print(f"plan: test {len(plan['test'])} eligible, dev {len(plan['dev'])}, fleurs {len(plan['fleurs'])}, "
              f"sha256 {hashlib.sha256(body).hexdigest()}")
        if a.upload:
            GuardedStore(raw).put(PLAN_KEY, body)
        return 0
    refused = frozenset(json.loads(Path(a.refused).read_text())) if a.refused else frozenset()
    build(GuardedStore(raw), secret, refused, upload=a.upload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
