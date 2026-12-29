"""FSboard reader (signtranslator/data_engineering/fsboard.py): wire format, shards, splits, cache, write-once."""
from __future__ import annotations

import hashlib
import importlib.util
import struct

import numpy as np
import pytest

from signtranslator.data.text_motion_dataset import DirectoryStore
from signtranslator.data_engineering import fsboard as F

# per-test markers (a missing optional package skips only the tests that need it, never the whole module)
def _has_module(name: str) -> bool:
    try:                                   # find_spec raises (not returns None) when a parent package, e.g. google, is missing
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


needs_protobuf = pytest.mark.skipif(not _has_module("google.protobuf"), reason="protobuf not installed")
needs_pyarrow = pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow not installed")


# ---- hand-written protobuf wire format (independent of the reader's run-time descriptor) -------------------------------

def varint(n: int) -> bytes:
    out = b""
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out += bytes([b | 0x80])
        else:
            return out + bytes([b])


def ld(field: int, payload: bytes) -> bytes:
    return varint(field << 3 | 2) + varint(len(payload)) + payload


def floats(values) -> bytes:          # Feature{float_list: FloatList{value (packed)}}
    return ld(2, ld(1, struct.pack(f"<{len(values)}f", *values))) if len(values) else b""


def int64(v: int) -> bytes:           # Feature{int64_list: Int64List{value (packed)}}
    return ld(3, ld(1, varint(v)))


def text(s: str) -> bytes:            # Feature{bytes_list: BytesList{value}}
    return ld(1, ld(1, s.encode()))


def flt(v: float) -> bytes:
    return ld(2, ld(1, struct.pack("<f", v)))


def entry(key: str, value: bytes) -> bytes:
    return ld(1, ld(1, key.encode()) + ld(2, value))


def sequence_example(context: dict, lists: dict) -> bytes:
    ctx = b"".join(entry(k, v) for k, v in context.items())
    fl = b"".join(entry(k, b"".join(ld(1, f) for f in frames)) for k, frames in lists.items())
    return ld(1, ctx) + ld(2, fl)


def make_example(frames=4, name="abcd_1_x.mp4", signer="abcd", prompt="Bob 12", pose_points=25, right_missing=(1,),
                 left_missing="all", fps=30.0, seed=0):
    rng = np.random.default_rng(seed)
    pose = rng.uniform(0, 1, size=(frames, pose_points, 3)).astype(np.float32)
    right = rng.uniform(0, 1, size=(frames, 21, 3)).astype(np.float32)
    left = rng.uniform(0, 1, size=(frames, 21, 3)).astype(np.float32)
    lists = {"timestamp": [int64(1000 * t) for t in range(frames)]}
    for a, axis in enumerate("xyz"):
        lists[f"{axis}_pose"] = [floats(pose[t, :, a]) for t in range(frames)]
        lists[f"{axis}_right_hand"] = [b"" if t in right_missing else floats(right[t, :, a]) for t in range(frames)]
        lists[f"{axis}_left_hand"] = [b"" if left_missing == "all" or t in left_missing else floats(left[t, :, a])
                                      for t in range(frames)]
        lists[f"{axis}_face"] = [floats(np.zeros(478)) for _ in range(frames)]
    context = {"video_name": text(name), "signer_id": text(signer), "prompt": text(prompt), "num_frames": int64(frames),
               "image/width": int64(1080), "image/height": int64(1920), "image/frame_rate": flt(fps)}
    return sequence_example(context, lists), dict(pose=pose, right=right, left=left)


@needs_protobuf
def test_decode_matches_hand_written_wire_bytes():
    raw, truth = make_example(frames=5, right_missing=(1, 3))
    clip = F.decode_example(raw, "daun_v3", "train")
    assert (clip.video_name, clip.signer_id, clip.prompt, clip.width, clip.height) == ("abcd_1_x.mp4", "abcd", "Bob 12", 1080, 1920)
    assert clip.fps == pytest.approx(30.0)
    np.testing.assert_array_equal(clip.pose, truth["pose"])
    for t in range(5):
        if t in (1, 3):
            assert np.isnan(clip.right[t]).all()
        else:
            np.testing.assert_array_equal(clip.right[t], truth["right"][t])
    assert np.isnan(clip.left).all()
    np.testing.assert_array_equal(clip.timestamps, [0, 1000, 2000, 3000, 4000])
    assert clip.record()["right_frames"] == 3 and clip.record()["left_frames"] == 0


@needs_protobuf
def test_pose_33_keeps_first_25_and_bad_lengths_raise():
    raw, truth = make_example(pose_points=33)
    clip = F.decode_example(raw, "daun_v3", "test")
    np.testing.assert_array_equal(clip.pose, truth["pose"][:, :25])
    bad, _ = make_example(pose_points=24)
    with pytest.raises(ValueError):
        F.decode_example(bad, "daun_v3", "test")


@needs_protobuf
def test_frame_count_mismatch_raises():
    raw, _ = make_example(frames=3)
    # rebuild with a num_frames that disagrees with the lists
    ctx = {"video_name": text("v.mp4"), "num_frames": int64(4)}
    lists = {f"{a}_pose": [floats(np.zeros(25))] * 3 for a in "xyz"}
    with pytest.raises(ValueError):
        F.decode_example(sequence_example(ctx, lists), "daun_v3", "test")


def test_clip_ident_is_the_converters_formula():
    name = "3d3f_711_20220825_185821_96.956_107.222.mp4"
    b = hashlib.md5(name.encode()).digest()[:4]
    expected = struct.unpack("<i", b[:3] + bytes([b[3] & 0x7F]))[0]
    assert F.clip_ident(name) == expected and expected >= 0
    # a name whose fourth digest byte has its top bit set: the converter clears it (a positive int32)
    high = next(f"v{k}.mp4" for k in range(1000) if hashlib.md5(f"v{k}.mp4".encode()).digest()[3] >= 0x80)
    b = hashlib.md5(high.encode()).digest()[:4]
    assert F.clip_ident(high) == int.from_bytes(b, "little") & 0x7FFFFFFF


def write_shard(path, examples):
    import pyarrow as pa
    table = pa.table({"serialized": pa.array(examples, type=pa.binary())})
    import pyarrow.feather as feather
    feather.write_feather(table, str(path))


@needs_protobuf
@needs_pyarrow
def test_iter_shard_from_path_and_bytes(tmp_path):
    exs = [make_example(seed=k, name=f"s{k}_v.mp4", signer=f"s{k}")[0] for k in range(3)]
    path = tmp_path / "daun_v3-test.arrow-00002-of-00020"
    write_shard(path, exs)
    clips = list(F.iter_shard(path))
    assert [c.signer_id for c in clips] == ["s0", "s1", "s2"] and all(c.split == "test" for c in clips)
    assert len(list(F.iter_shard(path, limit=2))) == 2
    from_bytes = list(F.iter_shard(path.read_bytes(), name=path.name))
    assert [c.video_name for c in from_bytes] == [c.video_name for c in clips]
    with pytest.raises(ValueError):
        next(F.iter_shard(path.read_bytes()))


def test_shard_names():
    m = F.parse_shard_name("x/y/dmk_v3-train.arrow-00099-of-00100")
    assert m == dict(study="dmk_v3", split="train", index=99, count=100)
    for bad in ("daun_v3-train.parquet-00000-of-00100", "daun_v3-train.arrow-00100-of-00100", "daun_v3-train.arrow-0-of-1"):
        with pytest.raises(ValueError):
            F.parse_shard_name(bad)
    assert F.cache_key("daun_v3-test.arrow-00001-of-00020") == \
        "acquisition/2026-10-17-v1/fsboard-v1/cache-v1/daun_v3/test/daun_v3-test.arrow-00001-of-00020.npz"
    assert F.source_key("daun_v3-test.arrow-00001-of-00020") == \
        "acquisition/2026-10-17-v1/fsboard-v1/daun_v3/landmarks/daun_v3-test.arrow-00001-of-00020"


def test_splits_and_dev_fraction():
    ids = [F.signer_key("daun_v3", f"{k:04x}") for k in range(4000)]
    dev = [i for i in ids if F.is_dev_signer(i)]
    assert 0.06 < len(dev) / len(ids) < 0.10
    assert all(F.assign_split("test", i) == "test" for i in dev[:50])        # test is never moved
    assert {F.assign_split("train", i) for i in dev} == {"dev"}
    assert F.assign_split("train", next(i for i in ids if not F.is_dev_signer(i))) == "train"
    with pytest.raises(ValueError):
        F.assign_split("val", "x")
    # independent of the order and process: a fixed salted hash
    h = int(hashlib.sha256(b"fsboard-dev-v1:" + dev[0].encode()).hexdigest()[:8], 16)
    assert h < 0.08 * 2 ** 32


def test_signer_disjointness_check():
    recs = [dict(signer_id="a", study="daun_v3", split="train"), dict(signer_id="b", study="daun_v3", split="test")]
    assert F.check_signer_disjoint(recs)["disjoint"]
    recs.append(dict(signer_id="a", study="daun_v3", split="test"))
    out = F.check_signer_disjoint(recs)
    assert not out["disjoint"] and any("daun_v3:a" in v for v in out["overlap"].values())


def test_signer_keys_are_study_prefixed():
    # the same 4-hex id in two studies is two signers until the metadata says otherwise
    recs = [dict(signer_id="a", study="daun_v3", split="train"), dict(signer_id="a", study="dmk_v3", split="test")]
    assert F.check_signer_disjoint(recs)["disjoint"]
    assert F.signer_key("dmk_v3", "08db") == "dmk_v3:08db"
    assert F.record_key(dict(signer_key="x:y", study="s", signer_id="z")) == "x:y"


@needs_protobuf
def test_cache_round_trip_keeps_nan_and_index():
    clips = [F.decode_example(make_example(seed=k, frames=3 + k, right_missing=(0,))[0], "daun_v3", "train") for k in range(3)]
    payload = F.pack_clips(clips, "daun_v3-train.arrow-00000-of-00100", "abc")
    shard = F.CachedShard.from_bytes(payload)
    assert len(shard) == 3 and shard.index["source_sha256"] == "abc"
    for k, c in enumerate(clips):
        rec, pose, left, right = shard.clip(k)
        assert rec["frames"] == c.frames and rec["prompt"] == c.prompt and rec["signer_key"] == "daun_v3:abcd"
        np.testing.assert_allclose(shard.times(k), np.arange(c.frames) * 1e-3)       # microseconds -> seconds
        np.testing.assert_allclose(pose, c.pose, atol=1e-3)
        assert np.isnan(right[0]).all() and np.isfinite(right[1:]).all() and np.isnan(left).all()


@needs_protobuf
def test_cache_with_wrong_offsets_is_refused():
    import io
    import json
    clips = [F.decode_example(make_example(seed=1)[0], "daun_v3", "train")]
    with np.load(io.BytesIO(F.pack_clips(clips, "n", "s"))) as z:
        parts = {k: z[k] for k in z.files}
    parts["offsets"] = np.array([0, 2])
    buf = io.BytesIO()
    np.savez(buf, **parts)
    with pytest.raises(ValueError):
        F.CachedShard.from_bytes(buf.getvalue())
    assert json.loads(str(parts["index"]))["version"] == F.CACHE_VERSION


def test_put_once_never_overwrites(tmp_path):
    store = DirectoryStore(tmp_path)
    assert F.put_once(store, "a/b.npz", b"one") == "written"
    assert F.put_once(store, "a/b.npz", b"one") == "already_present"
    assert F.put_once(store, "a/b.npz", b"two") == "exists_different"
    assert (tmp_path / "a/b.npz").read_bytes() == b"one"


def test_summary_counts_characters_without_text():
    recs = [dict(prompt="ab 1-", signer_id="x", study="daun_v3", frames=30, fps=30., width=1, height=1, right_frames=30, left_frames=0)]
    s = F.summarise(recs)
    assert s["characters"] == dict(letters=2, digits=1, spaces=1, other=1, other_symbols={"-": 1})
    assert s["letters_per_second_median"] == pytest.approx(2 / 1.0)


@needs_protobuf
def test_read_index_does_not_need_the_landmarks():
    import io
    clips = [F.decode_example(make_example(seed=1)[0], "daun_v3", "test")]
    with np.load(io.BytesIO(F.pack_clips(clips, "n", "s"))) as z:
        parts = {k: z[k] for k in z.files}
    parts["pose"] = np.zeros(1)                       # broken landmarks: only the index is read
    buf = io.BytesIO()
    np.savez(buf, **parts)
    assert F.read_index(buf.getvalue())["clips"][0]["signer_key"] == "daun_v3:abcd"
    with pytest.raises(ValueError):
        F.CachedShard.from_bytes(buf.getvalue())


def test_attribution_names_the_licence():
    assert "CC BY 4.0" in F.ATTRIBUTION and "Google" in F.ATTRIBUTION and "2407.15806" in F.ATTRIBUTION
