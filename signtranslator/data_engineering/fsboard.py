"""FSboard fingerspelling landmarks (Georg et al., arXiv 2407.15806; Google, CC BY 4.0): reader, splits and cache.

**Source.** R2 ``acquisition/2026-10-17-v1/fsboard-v1/{daun_v3,dmk_v3}/landmarks/<study>-<split>.arrow-NNNNN-of-MMMMM``.
Each shard is an Arrow IPC file with one ``serialized`` binary column; every row is a ``tf.train.SequenceExample``
(the dataset's own ``convert_arrow_to_parquet.py``, MIT, reads it with TensorFlow). TensorFlow is not needed here: the
seven message types of ``tensorflow/core/example/{feature,example}.proto`` are declared at run time with protobuf's
descriptor API (same field numbers, so the same wire format), and the shard is read with pyarrow.

**Context** (one per clip): ``video_name``, ``signer_id``, ``prompt`` (the phrase spelled), ``num_frames``,
``image/width``, ``image/height``, ``image/frame_rate``.

**Feature lists** (one entry per frame): ``{x,y,z,presence,visibility}_{pose,left_hand,right_hand,face}`` and
``timestamp``. Pose holds 25 points per frame (the upper-body subset, indices 0-24 of MediaPipe's 33; the converter also
allows 33), hands 21, face 478. An empty entry means the part was not detected in that frame. Coordinates are MediaPipe
Holistic's normalised image coordinates (x by width, y by height, z relative depth on roughly the scale of x).

Only pose and hands are kept (face is skipped: the recogniser does not read it). A clip becomes a :class:`Clip`:
float32 arrays with NaN on frames where the part was not detected.

**Signers.** A signer is identified by :func:`signer_key`, ``"<study>:<signer_id>"``: the two studies (``daun_v3``,
``dmk_v3``) are separate collections, and nothing seen so far shows that their 4-hex-digit ``signer_id`` values name the
same people (the metadata files had not arrived in R2 when this was written; the id scheme is to be confirmed there).

**Splits.** The dataset's own split comes from the shard name (``train`` / ``test``; FSboard's splits are disjoint by
signer). ``dev`` is a declared held-out subset of *train signers*: a signer is in dev when the first 8 hex digits of
SHA-256(``"fsboard-dev-v1:" + signer_key``) fall under :data:`DEV_FRACTION`. Test signers are never used for training or
model selection. :func:`check_signer_disjoint` verifies that no signer appears in two splits.

**Timestamps** are microseconds (``timestamp`` per frame; 33,333 or 41,812 steps at 30 or 23.9 fps). A few clips step
irregularly (10 of the first 300 checked), so features are resampled by these times, not by the nominal rate.

**Cache** (``cache-v1``): one ``.npz`` per shard: ``pose`` (N, 25, 3), ``left`` (N, 21, 3), ``right`` (N, 21, 3) float16
(NaN kept), ``offsets`` (clips + 1,) int64, ``timestamps`` (N,) int64, plus ``index`` (JSON: one record per clip, without
landmarks). Compressed, about 0.1 kB per frame (5.6 MB for 54,350 frames), against about 4.7 kB per frame in the source
shards (550 MB for 117,993 frames; the face dominates them).

**Attribution.** FSboard is (c) 2025 Google, CC BY 4.0 (:data:`ATTRIBUTION`); it travels in every training manifest and
checkpoint built from it.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import struct
from typing import Iterator, Mapping

import numpy as np

FSBOARD_PREFIX = "acquisition/2026-10-17-v1/fsboard-v1"
CACHE_VERSION = "cache-v1"
STUDIES = ("daun_v3", "dmk_v3")
SHARD_RE = re.compile(r"^(?P<study>[^-/]+)-(?P<split>[^-/]+)\.arrow-(?P<index>\d{5})-of-(?P<count>\d{5})$")
POSE_POINTS = 25
HAND_POINTS = 21
PARTS = ("pose", "left_hand", "right_hand")
DEV_SALT = "fsboard-dev-v1:"
DEV_FRACTION = 0.08
ATTRIBUTION = ("FSboard (Georg et al., arXiv 2407.15806), Copyright 2025 Google, licensed under CC BY 4.0 "
               "(https://creativecommons.org/licenses/by/4.0/); landmarks used as released, re-packed into a cache.")


def signer_key(study: str, signer_id: str) -> str:
    """The signer's identity across studies: ``"<study>:<signer_id>"``."""
    return f"{study}:{signer_id}"


# ---- tf.train.SequenceExample without TensorFlow -------------------------------------------------------------------

_SEQUENCE_EXAMPLE = None


def sequence_example_class():
    """The ``SequenceExample`` message class, built once from a run-time descriptor (package ``fsbtfex``)."""
    global _SEQUENCE_EXAMPLE
    if _SEQUENCE_EXAMPLE is not None:
        return _SEQUENCE_EXAMPLE
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    F = descriptor_pb2.FieldDescriptorProto
    fd = descriptor_pb2.FileDescriptorProto(name="fsbtfex/example.proto", package="fsbtfex", syntax="proto3")

    def message(name):
        m = fd.message_type.add()
        m.name = name
        return m

    def field(m, name, number, kind, label=F.LABEL_OPTIONAL, type_name=None, packed=None, oneof=None):
        f = m.field.add()
        f.name, f.number, f.type, f.label = name, number, kind, label
        if type_name:
            f.type_name = type_name
        if packed is not None:
            f.options.packed = packed
        if oneof is not None:
            f.oneof_index = oneof

    def map_field(m, name, entry, value_type):
        e = m.nested_type.add()
        e.name = entry
        e.options.map_entry = True
        field(e, "key", 1, F.TYPE_STRING)
        field(e, "value", 2, F.TYPE_MESSAGE, type_name=value_type)
        field(m, name, 1, F.TYPE_MESSAGE, F.LABEL_REPEATED, type_name=f".fsbtfex.{m.name}.{entry}")

    field(message("BytesList"), "value", 1, F.TYPE_BYTES, F.LABEL_REPEATED)
    field(message("FloatList"), "value", 1, F.TYPE_FLOAT, F.LABEL_REPEATED, packed=True)
    field(message("Int64List"), "value", 1, F.TYPE_INT64, F.LABEL_REPEATED, packed=True)
    m = message("Feature")
    m.oneof_decl.add().name = "kind"
    field(m, "bytes_list", 1, F.TYPE_MESSAGE, type_name=".fsbtfex.BytesList", oneof=0)
    field(m, "float_list", 2, F.TYPE_MESSAGE, type_name=".fsbtfex.FloatList", oneof=0)
    field(m, "int64_list", 3, F.TYPE_MESSAGE, type_name=".fsbtfex.Int64List", oneof=0)
    map_field(message("Features"), "feature", "FeatureEntry", ".fsbtfex.Feature")
    field(message("FeatureList"), "feature", 1, F.TYPE_MESSAGE, F.LABEL_REPEATED, type_name=".fsbtfex.Feature")
    map_field(message("FeatureLists"), "feature_list", "FeatureListEntry", ".fsbtfex.FeatureList")
    m = message("SequenceExample")
    field(m, "context", 1, F.TYPE_MESSAGE, type_name=".fsbtfex.Features")
    field(m, "feature_lists", 2, F.TYPE_MESSAGE, type_name=".fsbtfex.FeatureLists")
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    _SEQUENCE_EXAMPLE = message_factory.GetMessageClass(pool.FindMessageTypeByName("fsbtfex.SequenceExample"))
    return _SEQUENCE_EXAMPLE


def clip_ident(video_name: str) -> int:
    """The converter's positive int32 clip id: the first 4 bytes of MD5(video_name), top bit cleared."""
    b = hashlib.md5(video_name.encode("utf-8"), usedforsecurity=False).digest()[:4]
    return struct.unpack("<i", b[:3] + (b[3] & 0x7F).to_bytes(1, "little"))[0]


@dataclass
class Clip:
    """One FSboard clip: context and per-frame pose/hand landmarks (NaN where not detected)."""

    video_name: str
    signer_id: str
    prompt: str
    fps: float
    width: int
    height: int
    study: str
    split: str
    pose: np.ndarray        # (T, 25, 3)
    left: np.ndarray        # (T, 21, 3)
    right: np.ndarray       # (T, 21, 3)
    timestamps: np.ndarray  # (T,) int64, the source's per-frame timestamp (units as stored)

    @property
    def frames(self) -> int:
        return len(self.pose)

    @property
    def clip_id(self) -> int:
        return clip_ident(self.video_name)

    def record(self) -> dict:
        """The clip's context as a JSON-able dict (no landmarks)."""
        return dict(video_name=self.video_name, clip_id=self.clip_id, signer_id=self.signer_id,
                    signer_key=signer_key(self.study, self.signer_id), prompt=self.prompt,
                    fps=float(self.fps), width=int(self.width), height=int(self.height), study=self.study,
                    split=self.split, frames=int(self.frames),
                    left_frames=int(np.isfinite(self.left[:, 0, 0]).sum()),
                    right_frames=int(np.isfinite(self.right[:, 0, 0]).sum()),
                    pose_frames=int(np.isfinite(self.pose[:, 0, 0]).sum()))


def _context_value(feature):
    kind = feature.WhichOneof("kind")
    if kind is None:
        return None
    values = getattr(feature, kind).value
    if not len(values):
        return None
    v = values[0]
    return v.decode("utf-8") if kind == "bytes_list" else v


def _part(feature_lists, part: str, frames: int, points: int, allow: tuple[int, ...]) -> np.ndarray:
    """(frames, points, 3) float32 from ``x_part``, ``y_part``, ``z_part``; NaN on empty frames; the first ``points``
    of a longer entry (pose 33 -> 25). An entry whose length is not in ``allow`` (or 0) raises."""
    out = np.full((frames, points, 3), np.nan, dtype=np.float32)
    lists = []
    for axis in "xyz":
        key = f"{axis}_{part}"
        if key not in feature_lists:
            return out
        fl = feature_lists[key].feature
        if len(fl) != frames:
            raise ValueError(f"{key}: {len(fl)} entries for {frames} frames")
        lists.append(fl)
    for t in range(frames):
        rows = []
        for a, fl in enumerate(lists):
            f = fl[t]
            kind = f.WhichOneof("kind")
            n = 0 if kind is None else len(getattr(f, kind).value)
            if n == 0:
                rows = None
                break
            if kind != "float_list" or n not in allow:
                raise ValueError(f"{part} frame {t}: {kind} of length {n}, expected float_list of {allow}")
            rows.append(np.asarray(f.float_list.value, dtype=np.float32)[:points])
        if rows is not None:
            out[t] = np.stack(rows, axis=1)
    return out


def decode_example(serialized: bytes, study: str, split: str) -> Clip:
    """One serialized ``SequenceExample`` as a :class:`Clip`."""
    ex = sequence_example_class()()
    ex.ParseFromString(serialized)
    ctx = {k: _context_value(v) for k, v in ex.context.feature.items()}
    frames = int(ctx["num_frames"])
    lists = ex.feature_lists.feature_list
    timestamps = np.zeros(frames, dtype=np.int64)
    if "timestamp" in lists:
        ts = lists["timestamp"].feature
        if len(ts) != frames:
            raise ValueError(f"timestamp: {len(ts)} entries for {frames} frames")
        for t, f in enumerate(ts):
            if f.WhichOneof("kind") == "int64_list" and len(f.int64_list.value):
                timestamps[t] = f.int64_list.value[0]
    return Clip(video_name=str(ctx["video_name"]), signer_id=str(ctx.get("signer_id") or ""),
                prompt=str(ctx.get("prompt") or ""), fps=float(ctx.get("image/frame_rate") or 0.),
                width=int(ctx.get("image/width") or 0), height=int(ctx.get("image/height") or 0),
                study=study, split=split,
                pose=_part(lists, "pose", frames, POSE_POINTS, (25, 33)),
                left=_part(lists, "left_hand", frames, HAND_POINTS, (21,)),
                right=_part(lists, "right_hand", frames, HAND_POINTS, (21,)),
                timestamps=timestamps)


def parse_shard_name(name: str) -> dict:
    """``{study, split, index, count}`` of a shard file name; ValueError for anything else."""
    m = SHARD_RE.match(Path(name).name)
    if not m:
        raise ValueError(f"not an FSboard landmark shard name: {name!r}")
    d = m.groupdict()
    d["index"], d["count"] = int(d["index"]), int(d["count"])
    if d["index"] >= d["count"]:
        raise ValueError(f"shard index {d['index']} >= count {d['count']}")
    return d


def iter_shard(source, name: str | None = None, limit: int | None = None) -> Iterator[Clip]:
    """Clips of one Arrow shard (a path, or bytes with ``name`` giving the shard name)."""
    import pyarrow as pa
    import pyarrow.feather as feather
    if isinstance(source, (bytes, bytearray, memoryview)):
        if name is None:
            raise ValueError("bytes need the shard name")
        table = feather.read_table(pa.BufferReader(pa.py_buffer(source)), columns=["serialized"])
    else:
        name = name or Path(source).name
        table = feather.read_table(str(source), columns=["serialized"])
    meta = parse_shard_name(name)
    n = 0
    for chunk in table.column("serialized").chunks:
        for value in chunk:
            if limit is not None and n >= limit:
                return
            yield decode_example(value.as_py(), meta["study"], meta["split"])
            n += 1


# ---- splits ---------------------------------------------------------------------------------------------------------

def is_dev_signer(key: str, fraction: float = DEV_FRACTION) -> bool:
    """True for the declared dev subset of train signers (hash of the :func:`signer_key`, independent of order)."""
    h = int(hashlib.sha256((DEV_SALT + key).encode("utf-8")).hexdigest()[:8], 16)
    return h < fraction * 0x100000000


def is_held_out(key: str, salt: str, fraction: float) -> bool:
    """A declared hashed subset (any salt): SHA-256(salt + key)'s first 8 hex digits below ``fraction``."""
    h = int(hashlib.sha256((salt + key).encode("utf-8")).hexdigest()[:8], 16)
    return h < fraction * 0x100000000


def prompt_hash(prompt: str) -> str:
    """MD5 of the lower-cased, whitespace-normalised prompt (exclusion lists hold hashes, not phrases)."""
    return hashlib.md5(" ".join(str(prompt).lower().split()).encode("utf-8"), usedforsecurity=False).hexdigest()


def phrase_key(prompt: str) -> str:
    """v2's ONE phrase identity (dev/test phrase-unseen rule, G1, G0): MD5 of the letters-only (a-z) prompt, so near
    copies differing only in digits, spaces or punctuation are the same phrase; a prompt without letters falls back to
    :func:`prompt_hash`."""
    letters = "".join(c for c in str(prompt).lower() if "a" <= c <= "z")
    if not letters:
        return prompt_hash(prompt)
    return hashlib.md5(("letters:" + letters).encode("utf-8"), usedforsecurity=False).hexdigest()


def assign_split(dataset_split: str, key: str) -> str:
    """``train`` / ``dev`` / ``test`` from the dataset split and the :func:`signer_key`: the dataset's test stays test;
    train signers in the dev subset become dev."""
    if dataset_split in ("test", "validation"):
        return dataset_split
    if dataset_split != "train":
        raise ValueError(f"unknown FSboard split {dataset_split!r}")
    return "dev" if is_dev_signer(key) else "train"


def record_key(r: Mapping) -> str:
    return r.get("signer_key") or signer_key(r["study"], r["signer_id"])


def check_signer_disjoint(records) -> dict:
    """Signers (study-prefixed keys) per split and any signer found in more than one split (must be none)."""
    by = {}
    for r in records:
        key = record_key(r)
        by.setdefault(r["split_used"] if "split_used" in r else assign_split(r["split"], key), set()).add(key)
    names = sorted(by)
    overlap = {f"{a}&{b}": sorted(by[a] & by[b]) for i, a in enumerate(names) for b in names[i + 1:] if by[a] & by[b]}
    return dict(signers={k: len(v) for k, v in sorted(by.items())}, overlap=overlap, disjoint=not overlap)


# ---- compact cache --------------------------------------------------------------------------------------------------

def cache_key(shard_name: str) -> str:
    meta = parse_shard_name(shard_name)
    return f"{FSBOARD_PREFIX}/{CACHE_VERSION}/{meta['study']}/{meta['split']}/{Path(shard_name).name}.npz"


def source_key(shard_name: str) -> str:
    meta = parse_shard_name(shard_name)
    return f"{FSBOARD_PREFIX}/{meta['study']}/landmarks/{Path(shard_name).name}"


def pack_clips(clips, source_name: str, source_sha256: str) -> bytes:
    """The cache ``.npz`` of a list of clips (float16 landmarks, NaN kept; JSON index)."""
    clips = list(clips)
    lengths = [c.frames for c in clips]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    def cat(name, points):
        if not clips:
            return np.zeros((0, points, 3), np.float16)
        return np.concatenate([getattr(c, name) for c in clips]).astype(np.float16)

    index = dict(version=CACHE_VERSION, source=Path(source_name).name, source_sha256=source_sha256,
                 clips=[c.record() for c in clips])
    buf = io.BytesIO()
    np.savez_compressed(buf, pose=cat("pose", POSE_POINTS), left=cat("left", HAND_POINTS),
                        right=cat("right", HAND_POINTS), offsets=offsets,
                        timestamps=np.concatenate([c.timestamps for c in clips]) if clips else np.zeros(0, np.int64),
                        index=np.array(json.dumps(index, sort_keys=True)))
    return buf.getvalue()


@dataclass
class CachedShard:
    """A loaded cache file: landmark arrays and per-clip records."""

    pose: np.ndarray
    left: np.ndarray
    right: np.ndarray
    offsets: np.ndarray
    index: dict
    timestamps: np.ndarray | None = None

    @classmethod
    def from_bytes(cls, payload: bytes) -> "CachedShard":
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            shard = cls(pose=z["pose"], left=z["left"], right=z["right"], offsets=z["offsets"],
                        index=json.loads(str(z["index"])), timestamps=z["timestamps"])
        if len(shard.offsets) != len(shard.index["clips"]) + 1 or shard.offsets[-1] != len(shard.pose):
            raise ValueError("cache offsets do not match its index")
        return shard

    def __len__(self) -> int:
        return len(self.index["clips"])

    def times(self, i: int) -> np.ndarray | None:
        """The clip's frame times in seconds (from microsecond timestamps), or None when the cache holds none."""
        if self.timestamps is None or not len(self.timestamps):
            return None
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.timestamps[a:b].astype(np.float64) / 1e6

    def clip(self, i: int) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return (self.index["clips"][i], self.pose[a:b].astype(np.float32), self.left[a:b].astype(np.float32),
                self.right[a:b].astype(np.float32))


def put_once(store, key: str, payload: bytes) -> str:
    """Create ``key`` only if absent: ``written``; ``already_present`` when the stored bytes are the same;
    ``exists_different`` otherwise (never overwritten). R2: a conditional put (``IfNoneMatch``)."""
    digest = hashlib.sha256(payload).hexdigest()
    if hasattr(store, "s3"):
        from botocore.exceptions import ClientError
        try:
            store._call(lambda: store.s3.put_object(Bucket=store.bucket, Key=key, Body=payload,
                                                    Metadata={"sha256": digest}, IfNoneMatch="*"))
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in ("PreconditionFailed", "412"):
                raise
            return "already_present" if hashlib.sha256(store.get(key)).hexdigest() == digest else "exists_different"
        if hashlib.sha256(store.get(key)).hexdigest() != digest:
            raise IOError(f"R2 re-read mismatch for {key}")
        return "written"
    path = Path(store.root) / key
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "xb") as f:
            f.write(payload)
    except FileExistsError:
        return "already_present" if hashlib.sha256(path.read_bytes()).hexdigest() == digest else "exists_different"
    return "written"


def read_index(payload: bytes) -> dict:
    """Only the JSON index of a cache file (no landmark array is decompressed)."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        return json.loads(str(z["index"]))


def summarise(records, charset: Mapping[str, int] | None = None) -> dict:
    """Counts only (no prompt text): clips, signers, frames, rates, hand presence, characters by class."""
    records = list(records)
    chars = {}
    for r in records:
        for ch in r["prompt"].lower():
            chars[ch] = chars.get(ch, 0) + 1
    frames = np.array([r["frames"] for r in records]) if records else np.zeros(0)
    fps = np.array([r["fps"] for r in records]) if records else np.zeros(0)
    right = sum(r["right_frames"] for r in records)
    left = sum(r["left_frames"] for r in records)
    letters = sum(v for k, v in chars.items() if "a" <= k <= "z")
    digits = sum(v for k, v in chars.items() if "0" <= k <= "9")
    spaces = chars.get(" ", 0)
    other = {k: v for k, v in chars.items() if not ("a" <= k <= "z" or "0" <= k <= "9" or k == " ")}
    return dict(clips=len(records), signers=len({record_key(r) for r in records}), frames=int(frames.sum()),
                frames_median=float(np.median(frames)) if len(frames) else 0., fps_median=float(np.median(fps)) if len(fps) else 0.,
                sizes=sorted({f"{r['width']}x{r['height']}" for r in records}),
                right_hand_frame_share=right / max(1, int(frames.sum())), left_hand_frame_share=left / max(1, int(frames.sum())),
                characters=dict(letters=letters, digits=digits, spaces=spaces, other=sum(other.values()),
                                other_symbols=dict(sorted(other.items(), key=lambda kv: -kv[1]))),
                letters_per_second_median=float(np.median([sum(ch.isalpha() for ch in r["prompt"]) / (r["frames"] / r["fps"])
                                                           for r in records if r["fps"] > 0 and r["frames"] > 0]))
                if records else 0.)


# ---- the released-layout defect (measured 2026-12-26; reports/fingerspelling_l1_v2_diagnosis.md) -------------------
#
# In every released FSboard landmark checked (all 180 train shards of both studies: 24.0M pose frames and 21.6M hand
# frames), the per-frame ``x_<part>``, ``y_<part>`` and ``z_<part>`` lists are three overlapping windows of ONE
# interleaved row F = [x0, y0, z0, x1, y1, z1, ...]: x = F[0:n], y = F[1:n+1], z = F[2:n+2] (n = 25 pose or 21 hand
# values). Only F[0 : n+2] survives: pose points 0-8 (nose, eyes, ears; no shoulder, arm or wrist) and hand joints 0-6
# (wrist, thumb 1-4, index MCP 5 and PIP 6) plus x, y of joint 7. Running legacy Holistic on the dev-signer videos
# (display rotation applied) and cutting its rows the same way reproduces the released values (median |difference|
# 0.005 in normalised units); the uncut rows do not. Read as (T, n, 3) points, released "point" j is (F[j], F[j+1],
# F[j+2]): a true joint only when j is a multiple of 3. A model trained on the release (L1 v1) learns that mixture.

RELEASED_RECOVERABLE = {"pose": 9, "left_hand": 7, "right_hand": 7}


def released_windows(points: np.ndarray, n: int | None = None) -> np.ndarray:
    """The released layout from correctly laid-out (T, P, 3) points (a test aid and a bug-compatible view)."""
    a = np.asarray(points, dtype=np.float32)
    n = n or a.shape[1]
    flat = a.reshape(len(a), -1)
    if flat.shape[1] < n + 2:
        raise ValueError("too few points for the window")
    return np.stack([flat[:, 0:n], flat[:, 1:n + 1], flat[:, 2:n + 2]], axis=-1)


def release_layout_share(points: np.ndarray) -> float | None:
    """Share of present frames of a (T, P, 3) array whose y[j] == x[j+1] and z[j] == x[j+2] for every j: 1.0 for the
    released layout, about 0 for correct landmarks, None without a present frame."""
    a = np.asarray(points)
    a = a[np.isfinite(a).all(axis=(1, 2))]
    if not len(a):
        return None
    return float(((a[:, :-1, 1] == a[:, 1:, 0]).all(1) & (a[:, :-2, 2] == a[:, 2:, 0]).all(1)).mean())


def recover_released(points: np.ndarray, joints: int) -> np.ndarray:
    """True joints 0..joints-1 from a released (T, n, 3) array: F[i] = x[i] (i < n), F[n] = y[n-1], F[n+1] = z[n-1];
    joint j = F[3j : 3j+3]. Raises when a joint is not in the release (3 * joints > n + 2)."""
    r = np.asarray(points, dtype=np.float32)
    n = r.shape[1]
    if 3 * joints > n + 2:
        raise ValueError(f"joint {joints - 1} is not in the release (only {(n + 2) // 3} joints survive)")
    flat = np.concatenate([r[:, :, 0], r[:, -1:, 1], r[:, -1:, 2]], axis=1)
    return flat[:, :3 * joints].reshape(len(r), joints, 3)


def require_true_layout(points: np.ndarray, what: str, limit: float = 0.01) -> None:
    """Refuse landmarks in the released (defective) layout: training or reading on them needs an explicit recovery."""
    share = release_layout_share(points)
    if share is not None and share > limit:
        raise ValueError(f"{what}: {share:.0%} of present frames are in FSboard's released overlapping-window layout; "
                         "recover joints with recover_released() or use correctly laid-out landmarks")


__all__ = ["FSBOARD_PREFIX", "CACHE_VERSION", "STUDIES", "ATTRIBUTION", "signer_key", "record_key", "read_index", "Clip", "CachedShard", "decode_example", "iter_shard",
           "parse_shard_name", "assign_split", "is_dev_signer", "check_signer_disjoint", "cache_key", "source_key",
           "pack_clips", "put_once", "summarise", "sequence_example_class", "clip_ident", "RELEASED_RECOVERABLE",
           "released_windows", "release_layout_share", "recover_released", "require_true_layout", "is_held_out", "prompt_hash", "phrase_key"]
