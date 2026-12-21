"""Non-executing pickle reader: exact arrays from the accepted format, refusal of everything else, nothing run."""
from collections import OrderedDict
import io
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest
import torch

from signtranslator.data_engineering import safe_pickle as S


class _Evil:
    """Unpickling this runs a shell command that creates ``marker``."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


class _Call:
    """Pickles as ``func(*args)``, for building exact opcode patterns."""

    def __init__(self, func, args):
        self.func, self.args = func, args

    def __reduce__(self):
        return (self.func, self.args)


# ---- hostile inputs run in a child process with CPU, wall-clock and memory limits ----------------------------------------
# A regression in the reader's bounds (a mutant reached 10.7 GB) must fail the test, not exhaust the machine. The child
# gets RLIMIT_CPU, and RLIMIT_AS where the kernel accepts it (Linux; macOS refuses it). The parent also polls the child's
# resident memory and kills it above LIMIT_BYTES, which is the memory limit that holds on macOS.
LIMIT_CPU_SECONDS = 30
LIMIT_WALL_SECONDS = 90
LIMIT_BYTES = 2 * 2 ** 30
LIMIT_ADDRESS_SPACE = 8 * 2 ** 30          # virtual: importing torch reserves far more than it touches


def _resident_bytes(pid: int) -> int:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) * 1024 if out.isdigit() else 0


def run_limited(name: str) -> None:
    """Run this module's function ``name`` in a fresh interpreter under the limits above; fail on any limit or error."""
    here = Path(__file__).resolve()
    code = "\n".join((
        "import resource, sys",
        f"resource.setrlimit(resource.RLIMIT_CPU, ({LIMIT_CPU_SECONDS}, resource.getrlimit(resource.RLIMIT_CPU)[1]))",
        "try:",
        f"    resource.setrlimit(resource.RLIMIT_AS, ({LIMIT_ADDRESS_SPACE}, resource.getrlimit(resource.RLIMIT_AS)[1]))",
        "except (ValueError, OSError):",
        "    pass",
        f"sys.path[:0] = [{str(here.parent)!r}, {str(here.parents[1])!r}]",
        f"import {here.stem} as tests",
        f"tests.{name}()",
    ))
    with tempfile.TemporaryFile() as err:
        child = subprocess.Popen([sys.executable, "-W", "error", "-c", code], stdout=subprocess.DEVNULL, stderr=err)
        start, peak = time.monotonic(), 0
        while child.poll() is None:
            peak = max(peak, _resident_bytes(child.pid))
            if peak > LIMIT_BYTES or time.monotonic() - start > LIMIT_WALL_SECONDS:
                child.kill()
                child.wait()
                pytest.fail(f"{name}: killed at {peak / 2 ** 20:.0f} MiB resident after {time.monotonic() - start:.1f} s")
            time.sleep(.05)
        err.seek(0)
        message = err.read().decode(errors="replace")[-3000:]
    assert child.returncode == 0, f"{name} exited {child.returncode}:\n{message}"


def test_the_limits_stop_a_runaway_child():
    """The guard itself: a child that keeps allocating is stopped and the test fails, without exhausting memory."""
    # The parent's resident-memory poll kills it (pytest.fail), or the kernel stops it first (a nonzero exit, as on
    # CI runners where compressed or jetsam-killed pages hide the growth): both are a stopped child.
    with pytest.raises((pytest.fail.Exception, AssertionError), match="killed|exited"):
        run_limited("_runaway")


def _runaway():
    hold = []
    while True:
        hold.append(np.random.default_rng(len(hold)).random(2 ** 24))   # 128 MiB a step, touched, incompressible


def _arrays():
    return {"f4": np.arange(12, dtype=np.float32).reshape(3, 4) / 7, "f8": np.linspace(-1, 1, 5),
            "i8": np.array([[1, -2], [3, 2 ** 40]], dtype=np.int64), "i4": np.arange(-3, 3, dtype=np.int32),
            "u1": np.arange(7, dtype=np.uint8), "b1": np.array([True, False, True]),
            "fortran": np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),
            "empty": np.zeros((0, 3), dtype=np.float32), "scalar": np.array(2.5)}


@pytest.mark.parametrize("protocol", [3, 4])
def test_numpy_arrays_and_plain_values_come_back_exactly(protocol):
    payload = {**_arrays(), "n": 720, "s": "x", "x": 1.5, "none": None, "t": True, "nested": {"a": [1, (2, "b")]}}
    out = S.load(pickle.dumps(payload, protocol=protocol))
    assert set(out) == set(payload)
    for key, value in _arrays().items():
        assert out[key].dtype == value.dtype and out[key].shape == value.shape
        np.testing.assert_array_equal(out[key], value)
    assert out["n"] == 720 and out["s"] == "x" and out["x"] == 1.5 and out["none"] is None and out["t"] is True
    assert out["nested"] == {"a": [1, (2, "b")]}


@pytest.mark.parametrize("protocol", [3, 4])
def test_legacy_torch_tensors_come_back_exactly(protocol):
    tensors = {"b": torch.tensor([True, False, True, True]), "f": torch.arange(6, dtype=torch.float32).reshape(2, 3),
               "l": torch.tensor([[5, -6]], dtype=torch.int64), "d": torch.linspace(0, 1, 4, dtype=torch.float64)}
    out = S.load(pickle.dumps(tensors, protocol=protocol))
    for key, value in tensors.items():
        np.testing.assert_array_equal(out[key], value.numpy())
        assert out[key].dtype == value.numpy().dtype


def test_no_pickle_or_torch_loader_is_ever_called(monkeypatch):
    raw = pickle.dumps({"a": np.arange(3.), "b": torch.tensor([True, False])}, protocol=4)

    def forbidden(*args, **kwargs):
        raise AssertionError("a loader ran")

    for module, name in ((pickle, "load"), (pickle, "loads"), (pickle, "Unpickler"), (torch, "load"),
                         (np, "load")):
        monkeypatch.setattr(module, name, forbidden)
    import torch.storage as torch_storage
    monkeypatch.setattr(torch_storage, "_load_from_bytes", forbidden)
    out = S.load(raw)
    np.testing.assert_array_equal(out["a"], np.arange(3.))
    np.testing.assert_array_equal(out["b"], [True, False])


@pytest.mark.parametrize("protocol", [0, 1, 2, 3, 4, 5])
def test_a_pickle_that_runs_a_command_is_refused_and_nothing_runs(tmp_path, protocol):
    marker = tmp_path / "ran"
    raw = pickle.dumps({"smplx": np.zeros(3), "x": _Evil(marker)}, protocol=protocol)
    with pytest.raises(S.Refused):
        S.load(raw)
    assert not marker.exists()
    with pytest.raises(S.Refused):
        S.walk(raw)
    assert not marker.exists()


def test_a_command_hidden_inside_torch_storage_bytes_is_refused(tmp_path):
    marker = tmp_path / "ran"
    from torch._utils import _rebuild_tensor_v2
    from torch.storage import _load_from_bytes
    evil = pickle.dumps(_Evil(marker), protocol=2)
    tensor = _Call(_rebuild_tensor_v2, (_Call(_load_from_bytes, (evil,)), 0, (1,), (1,), False, OrderedDict()))
    raw = pickle.dumps({"left_valid": tensor}, protocol=4)
    with pytest.raises(S.Refused, match="not accepted|legacy|malformed"):
        S.load(raw)
    assert not marker.exists()


def test_an_accepted_global_in_another_pattern_is_refused():
    with pytest.raises(S.Refused):                      # an object dtype
        S.load(pickle.dumps(np.array([1, "a"], dtype=object), protocol=4))
    with pytest.raises(S.Refused):                      # a non-empty OrderedDict
        S.load(pickle.dumps(OrderedDict(a=1), protocol=4))
    with pytest.raises(S.Refused):                      # numpy.dtype called alone
        S.load(pickle.dumps(_Call(np.dtype, ("f4", False, True)), protocol=4))
    with pytest.raises(S.Refused):                      # big-endian data
        S.load(pickle.dumps(np.arange(3, dtype=">f4"), protocol=4))
    with pytest.raises(S.Refused):                      # a structured dtype
        S.load(pickle.dumps(np.zeros(2, dtype=[("a", "<f4")]), protocol=4))


def test_persistent_ids_outside_a_torch_record_are_refused():
    class P(pickle.Pickler):
        def persistent_id(self, obj):
            return ("storage", "x") if obj == "ref" else None

    stream = io.BytesIO()
    P(stream, protocol=4).dump({"a": "ref"})
    with pytest.raises(S.Refused, match="persistent id"):
        S.load(stream.getvalue())


def test_garbage_truncation_and_size_are_refused(monkeypatch):
    good = pickle.dumps({"a": np.arange(10.)}, protocol=4)
    for raw in (b"", b"\x00\x01\x02garbage", good[:len(good) // 2], good[:-1], b"\x80\x04N."[:-1]):
        with pytest.raises(S.Refused):
            S.load(raw)
    with pytest.raises(S.Refused):
        S.load("not bytes")
    monkeypatch.setattr(S, "MAX_BYTES", 16)
    with pytest.raises(S.Refused, match="over"):
        S.load(good)


def test_array_bytes_must_match_the_stated_shape():
    raw = bytearray(pickle.dumps(np.arange(4, dtype=np.float64), protocol=4))
    data = np.arange(4, dtype=np.float64).tobytes()
    at = bytes(raw).index(data)
    # shorten the declared shape (4,) -> (3,): the 32 data bytes no longer fit it
    shape_at = bytes(raw).rfind(b"K\x04", 0, at)
    assert shape_at > 0
    raw[shape_at + 1] = 3
    with pytest.raises(S.Refused, match="bytes for shape"):
        S.load(bytes(raw))


def test_the_refused_payload_is_live(tmp_path):
    """The control: the same payload does run under ``pickle.loads`` (it only touches a file in a temporary folder), so
    the refusals above are refusals of a working exploit."""
    marker = tmp_path / "ran"
    raw = pickle.dumps(_Evil(marker), protocol=4)
    with pytest.raises(S.Refused):
        S.load(raw)
    assert not marker.exists()
    pickle.loads(raw)
    assert marker.exists()


def _hostile_self_reference():
    looped = {}
    looped["self"] = looped
    with pytest.raises(S.Refused, match="self-referencing"):
        S.load(pickle.dumps(looped, protocol=4))


def test_self_reference_is_refused_in_a_limited_process():
    run_limited("_hostile_self_reference")


def test_non_boolean_bytes_are_refused():
    raw = bytearray(pickle.dumps(np.array([True, False, True]), protocol=4))
    at = bytes(raw).index(b"\x01\x00\x01")
    raw[at + 1] = 7
    with pytest.raises(S.Refused, match="boolean"):
        S.load(bytes(raw))
    raw = bytearray(pickle.dumps(torch.tensor([True, False, True]), protocol=4))
    at = bytes(raw).rindex(b"\x01\x00\x01")
    raw[at] = 2
    with pytest.raises(S.Refused, match="boolean"):
        S.load(bytes(raw))


# ---- review fixes (2026-12-20): torch-record checks, stream framing, amplification, bounded messages ------------------

class _Built:
    """Pickles as ``func(*args)`` followed by ``BUILD state``."""

    def __init__(self, func, args, state):
        self.func, self.args, self.state = func, args, state

    def __reduce__(self):
        return (self.func, self.args, self.state)


def _x(text: str) -> bytes:
    data = text.encode()
    return b"X" + len(data).to_bytes(4, "little") + data


def legacy(data: bytes, *, cls="FloatStorage", numel=None, magic=S.TORCH_MAGIC, version=S.TORCH_PROTOCOL,
           little=True, key="7", keys=None, extra=b"") -> bytes:
    """A legacy ``torch.save`` stream of one storage, written opcode by opcode so each field can be broken."""
    itemsize = {"FloatStorage": 4, "BoolStorage": 1, "LongStorage": 8, "HalfStorage": 2}[cls]
    count = len(data) // itemsize
    numel = count if numel is None else numel
    record = (b"\x80\x02(" + _x("storage") + b"ctorch\n" + cls.encode() + b"\n" + _x(key) + _x("cpu")
              + b"J" + numel.to_bytes(4, "little", signed=True) + b"NtQ.")
    return (pickle.dumps(magic, protocol=2) + pickle.dumps(version, protocol=2)
            + pickle.dumps({"protocol_version": 1001, "little_endian": little, "type_sizes": {"int": 4}}, protocol=2)
            + record + pickle.dumps([key] if keys is None else keys, protocol=2)
            + np.int64(count).tobytes() + data + extra)


def tensor_pickle(raw_storage: bytes, *, offset=0, size=(4,), stride=(1,)) -> bytes:
    from torch._utils import _rebuild_tensor_v2
    from torch.storage import _load_from_bytes
    call = _Call(_rebuild_tensor_v2, (_Call(_load_from_bytes, (raw_storage,)), offset, size, stride, False, OrderedDict()))
    return pickle.dumps({"t": call}, protocol=4)


FLOATS = np.arange(4, dtype="<f4").tobytes()


def test_a_hand_written_legacy_record_reads_back():
    np.testing.assert_array_equal(S.load(tensor_pickle(legacy(FLOATS)))["t"], np.arange(4, dtype=np.float32))
    np.testing.assert_array_equal(S.load(tensor_pickle(legacy(FLOATS), offset=1, size=(3,)))["t"], [1., 2., 3.])
    np.testing.assert_array_equal(S.load(tensor_pickle(legacy(FLOATS), size=(2, 2), stride=(2, 1)))["t"], [[0., 1.], [2., 3.]])


@pytest.mark.parametrize("storage, tensor, message", [
    (dict(), dict(size=(2, 2), stride=(1, 2)), "non-contiguous"),
    (dict(extra=b"\x00"), dict(), "storage length"),
    (dict(numel=5), dict(), "storage length"),
    (dict(magic=S.TORCH_MAGIC + 1), dict(), "legacy torch"),
    (dict(version=1000), dict(), "legacy torch"),
    (dict(little=False), dict(), "little-endian"),
    (dict(keys=["8"]), dict(), "keys"),
    (dict(keys=["7", "7"]), dict(), "keys"),
    (dict(cls="HalfStorage"), dict(), "not accepted"),
    (dict(), dict(offset=1), "runs past"),
    (dict(), dict(offset=-1), "offset"),
    (dict(), dict(size=(True,)), "shape"),
])
def test_every_torch_record_check_refuses(storage, tensor, message):
    data = np.zeros(2, "<f2").tobytes() if storage.get("cls") == "HalfStorage" else FLOATS
    with pytest.raises(S.Refused, match=message):
        S.load(tensor_pickle(legacy(data, **storage), **tensor))


def test_stream_framing_is_enforced(monkeypatch):
    good = pickle.dumps({"a": 1}, protocol=4)
    assert S.load(good) == {"a": 1}
    with pytest.raises(S.Refused, match="after the STOP"):
        S.load(good + b"N.")
    with pytest.raises(S.Refused, match="PROTO"):
        S.load(b"K\x01.")
    with pytest.raises(S.Refused, match="PROTO"):
        S.load(pickle.dumps(1, protocol=1))
    with pytest.raises(S.Refused, match="malformed stack"):
        S.load(b"\x80\x04K\x01K\x02.")
    monkeypatch.setattr(S, "MAX_MEMO", 2)
    with pytest.raises(S.Refused, match="memo"):
        S.load(pickle.dumps({"a": "x", "b": "y", "c": "z"}, protocol=4))


def test_array_reconstruction_arguments_and_shape_types_are_checked():
    from numpy._core.multiarray import _reconstruct
    state = (1, (1,), np.dtype("<f8"), False, b"\x00" * 8)
    assert S.load(pickle.dumps(_Built(_reconstruct, (np.ndarray, (0,), b"b"), state), protocol=4)).shape == (1,)
    for args in ((np.ndarray, (1,), b"b"), (np.ndarray, (0,), b"c"), (np.ndarray, (0,))):
        with pytest.raises(S.Refused, match="unusual arguments"):
            S.load(pickle.dumps(_Built(_reconstruct, args, state), protocol=4))
    with pytest.raises(S.Refused, match="without its state"):
        S.load(pickle.dumps(_Call(_reconstruct, (np.ndarray, (0,), b"b")), protocol=4))
    with pytest.raises(S.Refused, match="shape"):
        S.load(pickle.dumps(_Built(_reconstruct, (np.ndarray, (0,), b"b"), (1, (True,), np.dtype("<f8"), False, b"\x00" * 8)), protocol=4))


def _hostile_amplification():
    block = np.zeros(2 ** 17)                                    # 1 MiB
    raw = pickle.dumps([block] * 200, protocol=4)
    assert len(raw) < 2 ** 21
    out = S.load(raw)
    assert len(out) == 200 and all(a is out[0] for a in out)
    chain = ()
    for _ in range(22):
        chain = (chain, chain)
    raw = pickle.dumps(chain, protocol=4)
    assert len(raw) < 1000
    start = time.perf_counter()
    out = S.load(raw)
    assert time.perf_counter() - start < 1. and out[0] is out[1]
    deep = ()
    for _ in range(S.MAX_DEPTH + 5):
        deep = (deep,)
    with pytest.raises(S.Refused, match="nested deeper"):
        S.load(pickle.dumps(deep, protocol=4))
    S.MAX_MATERIALISED = 1000                                     # this process is the child: nothing to restore
    with pytest.raises(S.Refused, match="exceed"):
        S.load(pickle.dumps(np.zeros(200), protocol=4))


def test_shared_nodes_are_built_once_and_depth_and_bytes_are_bounded():
    run_limited("_hostile_amplification")


def _hostile_messages():
    from numpy._core.multiarray import _reconstruct
    chain = ()
    for _ in range(60):
        chain = (chain, chain)
    hostile = [
        _Built(_reconstruct, (np.ndarray, (0,), b"b"), (1, chain, np.dtype("<f8"), False, b"")),        # shape
        _Built(_reconstruct, (np.ndarray, (0,), b"b"), (1, (1,), _Call(np.dtype, ([1, 2], False, True)), False, b"")),
        _Built(_reconstruct, (np.ndarray, (0,), b"b"), (1, (1,), _Call(np.dtype, (10 ** 4000, False, True)), False, b"")),
        _Built(_reconstruct, (np.ndarray, (0,), b"b"), (1, (1,), _Call(np.dtype, (chain, False, True)), False, b"")),
    ]
    for value in hostile:
        raw = pickle.dumps({"x": value}, protocol=4)
        start = time.perf_counter()
        with pytest.raises(S.Refused) as error:
            S.load(raw)
        assert time.perf_counter() - start < 1. and len(str(error.value)) < 400
    long_name = b"\x80\x04\x8c\x05numpy\x8d" + (10 ** 6).to_bytes(8, "little") + b"a" * 10 ** 6 + b"\x93."
    with pytest.raises(S.Refused) as error:
        S.load(long_name)
    assert len(str(error.value)) < 400


def test_refusal_messages_stay_short_and_fast_on_hostile_values():
    run_limited("_hostile_messages")
