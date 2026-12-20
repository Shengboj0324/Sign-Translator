"""A non-executing reader for the pickle format SignAvatars uses: numpy arrays, plain values and legacy torch tensors.

SignAvatars ships its SMPL-X fits as pickles. ``pickle.load`` and ``torch.load`` run code named inside the file, and the
project's restricted unpickler (``scripts/third_path.py``) refuses these files because their tensors are rebuilt by
``torch.storage._load_from_bytes``, which itself calls ``torch.load``. This module never calls ``pickle.load``,
``torch.load``, ``find_class`` or any constructor named by the file. It walks the opcode stream with
``pickletools.genops`` (a parser: it decodes opcodes and their arguments and executes nothing) on a symbolic stack, and
then builds numpy arrays itself, by ``numpy.frombuffer`` on the raw bytes, from the shape and dtype the stream states.

**What is accepted, and nothing else.**

- Opcodes: those listed in ``OPCODES`` (protocol 2-5 framing, memo, marks, small ints, floats, strings, bytes, tuples,
  lists, dicts, ``STACK_GLOBAL``/``GLOBAL``, ``REDUCE``, ``BUILD``, and ``BINPERSID`` inside a torch storage record
  only). ``INST``, ``OBJ``, ``NEWOBJ``, ``NEWOBJ_EX``, the extension registry, text persistent ids and every other
  opcode refuse.
- Globals: exactly ``GLOBALS`` (numpy's array reconstruction and dtype, torch's tensor rebuild and legacy storage load,
  ``collections.OrderedDict``) in the outer stream, and exactly the storage classes of ``STORAGES`` inside a torch
  record. A global is a name on the symbolic stack; it is never imported.
- Shapes of use: a global may appear only in the exact call patterns of numpy arrays and legacy torch tensors
  (``_Builder``). ``OrderedDict`` only empty (a tensor's backward hooks). Dtypes: little-endian or byte-order-free
  ``f4``, ``f8``, ``i4``, ``i8``, ``u1``, ``b1``. A byte count that does not match the stated shape refuses.

**Legacy torch tensors.** ``_load_from_bytes`` holds a legacy ``torch.save`` stream: five pickles (magic number,
protocol version 1001, system info, the object, the storage keys) and then, per storage, an int64 element count and the
raw elements. Each pickle goes through the same symbolic walk; the object must be one storage persistent id
``('storage', <StorageClass>, key, location, numel)``; the tensor is that storage's elements at the stated offset,
size and contiguous stride.

**Size and shape of what is built.** The stream must start with ``PROTO`` (protocols 2-5) and end at its ``STOP``: data
after it refuses. A node the stream shares through the memo is built once and shared, never rebuilt per reference;
nesting deeper than ``MAX_DEPTH`` refuses, a self-reference refuses, and the arrays built may total at most
``MAX_MATERIALISED`` bytes. Refusal messages quote file values only through :func:`_short`, which type-checks before
it formats or hashes and bounds what it prints.

A refusal raises :class:`Refused`. Nothing named by the file is ever imported or called, so nothing in a refused file
runs, whatever it names; arrays already built when a later check refuses are discarded with the refusal.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import io
import math
import pickletools

import numpy as np

MAX_BYTES = 256 * 2 ** 20          # a pickle larger than this refuses unread
MAX_MEMO = 100_000
MAX_DEPTH = 32                     # nesting of containers and calls; SignAvatars' files nest 4 deep
MAX_MATERIALISED = 512 * 2 ** 20   # total bytes of the arrays one file may build
TORCH_MAGIC = 0x1950A86A20F9469CFC6C
TORCH_PROTOCOL = 1001

OPCODES = frozenset({
    "PROTO", "FRAME", "STOP", "MARK", "MEMOIZE", "BINPUT", "LONG_BINPUT", "BINGET", "LONG_BINGET",
    "EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "APPEND", "APPENDS",
    "SETITEM", "SETITEMS", "NONE", "NEWTRUE", "NEWFALSE", "BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT",
    "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "SHORT_BINBYTES", "BINBYTES", "BINBYTES8",
    "STACK_GLOBAL", "GLOBAL", "REDUCE", "BUILD", "BINPERSID",
})
NUMPY_RECONSTRUCT = (("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"))
NUMPY_NDARRAY, NUMPY_DTYPE = ("numpy", "ndarray"), ("numpy", "dtype")
TORCH_REBUILD, TORCH_LOAD_BYTES = ("torch._utils", "_rebuild_tensor_v2"), ("torch.storage", "_load_from_bytes")
ORDERED_DICT = ("collections", "OrderedDict")
GLOBALS = frozenset({*NUMPY_RECONSTRUCT, NUMPY_NDARRAY, NUMPY_DTYPE, TORCH_REBUILD, TORCH_LOAD_BYTES, ORDERED_DICT})
STORAGES = {("torch", "BoolStorage"): "b1", ("torch", "ByteStorage"): "u1", ("torch", "FloatStorage"): "f4",
            ("torch", "DoubleStorage"): "f8", ("torch", "IntStorage"): "i4", ("torch", "LongStorage"): "i8"}
DTYPES = {"f4": "<f4", "f8": "<f8", "i4": "<i4", "i8": "<i8", "u1": "u1", "b1": "?"}


class Refused(ValueError):
    """The stream holds something outside the accepted format. Nothing was executed."""


def _short(value, depth: int = 0) -> str:
    """A bounded description of an untrusted value for a refusal message: types are checked before anything is
    formatted or hashed, long strings and big integers are cut, and containers show at most four items two levels
    deep, so a shared or huge structure costs nothing to describe."""
    if value is None or type(value) in (bool, float):
        return repr(value)
    if type(value) is int:
        return repr(value) if -10 ** 18 < value < 10 ** 18 else f"<int of {value.bit_length()} bits>"
    if type(value) in (str, bytes):
        return repr(value[:40]) + (f"...<{len(value)}>" if len(value) > 40 else "")
    if type(value) in (tuple, list):
        if depth >= 2:
            return f"<{type(value).__name__} of {len(value)}>"
        items = ", ".join(_short(v, depth + 1) for v in value[:4])
        return f"{type(value).__name__}({items}{', ...' if len(value) > 4 else ''})"
    if type(value) is Global:
        return f"<global {_short(value.module, 2)}.{_short(value.name, 2)}>"
    if type(value) is Call:
        return f"<call of {_short(value.func, depth + 1)}>"
    return f"<{type(value).__name__}>"


@dataclass(frozen=True)
class Global:
    module: str
    name: str


@dataclass
class Call:
    """A ``REDUCE`` that was recorded, never performed."""

    func: Global
    args: tuple
    state: object = None
    built: bool = False


@dataclass(frozen=True)
class PersistentId:
    pid: tuple


class _Mark:
    pass


_MARK = _Mark()


@dataclass
class _Machine:
    globals_allowed: frozenset
    persistent_ids: bool = False
    stack: list = field(default_factory=list)
    marks: list = field(default_factory=list)
    memo: dict = field(default_factory=dict)

    def pop_mark(self) -> list:
        if not self.marks:
            raise Refused("no mark to pop")
        start = self.marks.pop()
        items = self.stack[start:]
        del self.stack[start:]
        if any(item is _MARK for item in items):
            raise Refused("nested mark")
        return items

    def top(self):
        if not self.stack:
            raise Refused("empty stack")
        return self.stack[-1]

    def pop(self):
        if not self.stack:
            raise Refused("stack underflow")
        value = self.stack.pop()
        if value is _MARK:
            raise Refused("a mark used as a value")
        return value

    def global_(self, module, name) -> Global:
        if not isinstance(module, str) or not isinstance(name, str):
            raise Refused("a global named by a non-string")
        if (module, name) not in self.globals_allowed:
            raise Refused(f"global {_short(module)}.{_short(name)} is not accepted")
        return Global(module, name)


def walk(raw: bytes, *, globals_allowed: frozenset = GLOBALS, persistent_ids: bool = False, stream=None):
    """The object a pickle describes, as plain values, dicts, lists, tuples and unperformed :class:`Call` records.

    ``raw`` is a whole pickle; ``stream`` (an open binary stream positioned at a pickle) reads one pickle and leaves the
    stream after its ``STOP``. Every opcode is checked against ``OPCODES`` before it acts."""
    if stream is None:
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            raise Refused("not bytes")
        if len(raw) > MAX_BYTES:
            raise Refused(f"{len(raw)} bytes, over {MAX_BYTES}")
        stream = io.BytesIO(bytes(raw))
        whole = True
    else:
        whole = False
    m = _Machine(globals_allowed, persistent_ids)
    first = True
    try:
        ops = pickletools.genops(stream)
        for op, arg, _ in ops:
            name = op.name
            if name not in OPCODES:
                raise Refused(f"opcode {name} is not accepted")
            if first and name != "PROTO":
                raise Refused("the stream does not start with a PROTO opcode")
            first = False
            if name == "PROTO":
                if type(arg) is not int or arg not in (2, 3, 4, 5):
                    raise Refused(f"protocol {_short(arg)}")
            elif name == "FRAME":
                continue
            elif name == "STOP":
                if len(m.stack) != 1 or m.marks:
                    raise Refused("STOP with a malformed stack")
                if whole and stream.read(1):
                    raise Refused("data after the STOP opcode")
                return m.stack[0]
            elif name == "MARK":
                m.marks.append(len(m.stack))
                m.stack.append(_MARK)
                m.marks[-1] += 1  # items start after the mark object
            elif name == "MEMOIZE":
                m.memo[len(m.memo)] = m.top()
            elif name in ("BINPUT", "LONG_BINPUT"):
                m.memo[arg] = m.top()
            elif name in ("BINGET", "LONG_BINGET"):
                if arg not in m.memo:
                    raise Refused(f"memo {_short(arg)} unset")
                m.stack.append(m.memo[arg])
            elif name == "EMPTY_DICT":
                m.stack.append({})
            elif name == "EMPTY_LIST":
                m.stack.append([])
            elif name == "EMPTY_TUPLE":
                m.stack.append(())
            elif name == "TUPLE":
                items = m.pop_mark()
                if m.stack.pop() is not _MARK:
                    raise Refused("mark mismatch")
                m.stack.append(tuple(items))
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                n = int(name[-1])
                items = [m.pop() for _ in range(n)][::-1]
                m.stack.append(tuple(items))
            elif name == "APPEND":
                value = m.pop()
                target = m.top()
                if not isinstance(target, list):
                    raise Refused("APPEND to a non-list")
                target.append(value)
            elif name == "APPENDS":
                items = m.pop_mark()
                if m.stack.pop() is not _MARK:
                    raise Refused("mark mismatch")
                target = m.top()
                if not isinstance(target, list):
                    raise Refused("APPENDS to a non-list")
                target.extend(items)
            elif name == "SETITEM":
                value, key = m.pop(), m.pop()
                target = m.top()
                if not isinstance(target, dict) or not isinstance(key, (str, int)):
                    raise Refused("SETITEM on a non-dict or with a non-plain key")
                target[key] = value
            elif name == "SETITEMS":
                items = m.pop_mark()
                if m.stack.pop() is not _MARK:
                    raise Refused("mark mismatch")
                target = m.top()
                if not isinstance(target, dict) or len(items) % 2:
                    raise Refused("SETITEMS on a non-dict")
                for key, value in zip(items[::2], items[1::2]):
                    if not isinstance(key, (str, int)):
                        raise Refused("a non-plain dict key")
                    target[key] = value
            elif name == "NONE":
                m.stack.append(None)
            elif name == "NEWTRUE":
                m.stack.append(True)
            elif name == "NEWFALSE":
                m.stack.append(False)
            elif name in ("BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT",
                          "SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8"):
                m.stack.append(arg)
            elif name in ("SHORT_BINBYTES", "BINBYTES", "BINBYTES8"):
                m.stack.append(bytes(arg))
            elif name == "STACK_GLOBAL":
                gname, module = m.pop(), m.pop()
                m.stack.append(m.global_(module, gname))
            elif name == "GLOBAL":
                parts = str(arg).split(" ")
                if len(parts) != 2:
                    raise Refused("malformed GLOBAL")
                m.stack.append(m.global_(*parts))
            elif name == "REDUCE":
                args, func = m.pop(), m.pop()
                if not isinstance(func, Global) or not isinstance(args, tuple):
                    raise Refused("REDUCE of a non-global or with non-tuple arguments")
                m.stack.append(Call(func, args))
            elif name == "BUILD":
                state = m.pop()
                target = m.top()
                if not isinstance(target, Call) or target.built:
                    raise Refused("BUILD on something other than a fresh recorded call")
                target.state, target.built = state, True
            elif name == "BINPERSID":
                if not m.persistent_ids:
                    raise Refused("a persistent id outside a torch storage record")
                pid = m.pop()
                if not isinstance(pid, tuple):
                    raise Refused("a non-tuple persistent id")
                m.stack.append(PersistentId(pid))
            else:  # pragma: no cover - OPCODES and this chain are kept equal
                raise Refused(f"opcode {name} has no handler")
            if len(m.memo) > MAX_MEMO:
                raise Refused("memo too large")
    except Refused:
        raise
    except Exception as error:  # a malformed stream: genops raises ValueError on garbage, EOF, bad args
        raise Refused(f"malformed pickle stream: {type(error).__name__}: {_short(str(error))}") from None
    raise Refused("no STOP opcode")


def _shape(value) -> tuple[int, ...]:
    if not isinstance(value, tuple) or not all(type(v) is int and v >= 0 for v in value):
        raise Refused(f"shape {_short(value)}")
    return value


def _dtype(call) -> str:
    """A numpy dtype record: ``dtype(code, False, True)`` built with ``(3, order, None, None, None, -1, -1, 0)``."""
    if not (isinstance(call, Call) and call.func == Global(*NUMPY_DTYPE) and len(call.args) == 3):
        raise Refused("an array dtype that is not a plain numpy dtype")
    code, align, copy = call.args
    if type(code) is not str or code not in DTYPES or align is not False or copy is not True:
        raise Refused(f"dtype {_short(code)}")
    state = call.state
    if not (isinstance(state, tuple) and len(state) == 8 and state[0] == 3 and state[2:5] == (None, None, None)):
        raise Refused("a structured or unusual dtype")
    order = state[1]
    if type(order) is not str or order not in ("<", "|"):
        raise Refused(f"byte order {_short(order)}")
    return DTYPES[code]


def _numpy_array(call: Call) -> np.ndarray:
    """``_reconstruct(ndarray, (0,), b'b')`` built with ``(1, shape, dtype, fortran, raw)``."""
    if len(call.args) != 3 or call.args[0] != Global(*NUMPY_NDARRAY) or call.args[1] != (0,) or call.args[2] != b"b":
        raise Refused("an array reconstruction with unusual arguments")
    state = call.state
    if not (call.built and isinstance(state, tuple) and len(state) == 5 and state[0] == 1):
        raise Refused("an array without its state")
    _, shape, dtype, fortran, raw = state
    shape, dtype = _shape(shape), _dtype(dtype)
    if not isinstance(raw, bytes) or type(fortran) is not bool:
        raise Refused("array data is not raw bytes")
    count = math.prod(shape)                     # Python integers: no overflow can make a wrong count match
    if len(raw) != count * np.dtype(dtype).itemsize:
        raise Refused(f"{len(raw)} bytes for shape {shape} of {dtype}")
    return _checked(np.frombuffer(raw, dtype=dtype)).reshape(shape, order="F" if fortran else "C").copy()


def _checked(flat: np.ndarray) -> np.ndarray:
    """Booleans must be stored as 0 or 1: any other byte is not a boolean numpy or torch would write."""
    if flat.dtype == np.bool_ and np.any(flat.view(np.uint8) > 1):
        raise Refused("boolean bytes other than 0 and 1")
    return flat


def torch_legacy_storage(raw: bytes) -> np.ndarray:
    """The one storage of a legacy ``torch.save`` stream, as a flat array, without loading it."""
    if not isinstance(raw, bytes):
        raise Refused("storage bytes are not bytes")
    stream = io.BytesIO(raw)
    magic = walk(None, globals_allowed=frozenset(), stream=stream)
    version = walk(None, globals_allowed=frozenset(), stream=stream)
    info = walk(None, globals_allowed=frozenset(), stream=stream)
    if type(magic) is not int or magic != TORCH_MAGIC or type(version) is not int or version != TORCH_PROTOCOL:
        raise Refused("not a legacy torch stream")
    if not (isinstance(info, dict) and info.get("little_endian") is True):
        raise Refused("not a little-endian torch stream")
    obj = walk(None, globals_allowed=frozenset(STORAGES), persistent_ids=True, stream=stream)
    keys = walk(None, globals_allowed=frozenset(), stream=stream)
    if not isinstance(obj, PersistentId):
        raise Refused("the torch record is not a bare storage")
    pid = obj.pid
    if not (len(pid) in (5, 6) and type(pid[0]) is str and pid[0] == "storage" and isinstance(pid[1], Global)
            and isinstance(pid[2], str) and isinstance(pid[3], str) and type(pid[4]) is int and pid[4] >= 0 and (len(pid) == 5 or pid[5] is None)):
        raise Refused(f"storage id {_short(pid)}")
    dtype = STORAGES[(pid[1].module, pid[1].name)]
    if not (type(keys) is list and len(keys) == 1 and type(keys[0]) is str and keys[0] == pid[2]):
        raise Refused("storage keys do not name exactly the one storage")
    head = stream.read(8)
    if len(head) != 8:
        raise Refused("truncated storage")
    numel = int(np.frombuffer(head, "<i8")[0])
    size = numel * np.dtype(DTYPES[dtype]).itemsize
    data = stream.read(size)
    if numel != pid[4] or len(data) != size or stream.read(1):
        raise Refused("storage length does not match its record")
    return _checked(np.frombuffer(data, dtype=DTYPES[dtype])).copy()


def _torch_tensor(call: Call, storages: dict) -> np.ndarray:
    """``_rebuild_tensor_v2(_load_from_bytes(raw), offset, size, stride, requires_grad, OrderedDict())``."""
    if call.built or len(call.args) not in (6, 7):
        raise Refused("a tensor rebuild with unusual arguments")
    storage, offset, size, stride, requires_grad, hooks = call.args[:6]
    if len(call.args) == 7 and call.args[6] is not None:
        raise Refused("tensor metadata")
    if not (isinstance(storage, Call) and storage.func == Global(*TORCH_LOAD_BYTES) and not storage.built
            and len(storage.args) == 1):
        raise Refused("a tensor whose storage is not legacy bytes")
    if not (isinstance(hooks, Call) and hooks.func == Global(*ORDERED_DICT) and hooks.args == () and not hooks.built):
        raise Refused("tensor hooks that are not an empty OrderedDict")
    if type(requires_grad) is not bool or type(offset) is not int or offset < 0:
        raise Refused("tensor offset or flags")
    size, stride = _shape(size), _shape(stride)
    expected = tuple(math.prod(size[k + 1:]) for k in range(len(size)))
    if len(stride) != len(size) or any(s != e for s, e, n in zip(stride, expected, size) if n > 1):
        raise Refused("a non-contiguous tensor")
    if id(storage) not in storages:              # a storage shared by several tensors is parsed once
        storages[id(storage)] = torch_legacy_storage(storage.args[0])
    flat = storages[id(storage)]
    count = math.prod(size)
    if offset + count > len(flat):
        raise Refused("tensor runs past its storage")
    return flat[offset:offset + count].reshape(size).copy()


class _Builder:
    """Builds the walked tree. Each node is built once, keyed by identity, so memo sharing never multiplies work or
    memory; depth, self-reference and the total bytes of built arrays are bounded."""

    def __init__(self) -> None:
        self.done: dict = {}
        self.active: set = set()
        self.storages: dict = {}
        self.bytes = 0
        self.keep: list = []          # holds every built node, so no id is reused while building

    def build(self, value, depth: int = 0):
        if value is None or type(value) in (str, int, float, bool, bytes):
            return value
        if depth > MAX_DEPTH:
            raise Refused(f"nested deeper than {MAX_DEPTH}")
        key = id(value)
        if key in self.done:
            return self.done[key]
        if key in self.active:
            raise Refused("a self-referencing object")
        self.active.add(key)
        try:
            out = self._build(value, depth)
        finally:
            self.active.discard(key)
        if isinstance(out, np.ndarray):
            self.bytes += out.nbytes
            if self.bytes > MAX_MATERIALISED:
                raise Refused(f"the arrays built exceed {MAX_MATERIALISED} bytes")
        self.done[key] = out
        self.keep.append(value)
        return out

    def _build(self, value, depth: int):
        if type(value) is dict:
            return {k: self.build(v, depth + 1) for k, v in value.items()}
        if type(value) is list:
            return [self.build(v, depth + 1) for v in value]
        if type(value) is tuple:
            return tuple(self.build(v, depth + 1) for v in value)
        if type(value) is Call:
            if value.func in (Global(*g) for g in NUMPY_RECONSTRUCT):
                return _numpy_array(value)
            if value.func == Global(*TORCH_REBUILD):
                return _torch_tensor(value, self.storages)
            if value.func == Global(*ORDERED_DICT) and value.args == () and not value.built:
                return OrderedDict()
        raise Refused(f"an object outside the accepted format: {_short(value)}")


def load(raw: bytes):
    """The pickle's content with every array as a numpy array, or :class:`Refused`. Never executes the pickle."""
    tree = walk(raw)
    try:
        return _Builder().build(tree)
    except Refused:
        raise
    except RecursionError:
        raise Refused("a self-referencing or too deeply nested object") from None
    except Exception as error:
        raise Refused(f"an object outside the accepted format: {type(error).__name__}: {_short(str(error))}") from None


__all__ = ["Refused", "load", "walk", "torch_legacy_storage", "GLOBALS", "STORAGES", "OPCODES", "MAX_BYTES",
           "MAX_DEPTH", "MAX_MATERIALISED", "MAX_MEMO"]
