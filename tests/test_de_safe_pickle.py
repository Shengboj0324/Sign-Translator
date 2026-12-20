"""Non-executing pickle reader: exact arrays from the accepted format, refusal of everything else, nothing run."""
from collections import OrderedDict
import io
import os
import pickle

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


def test_self_reference_and_non_boolean_bytes_are_refused():
    looped = {}
    looped["self"] = looped
    with pytest.raises(S.Refused, match="self-referencing"):
        S.load(pickle.dumps(looped, protocol=4))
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
