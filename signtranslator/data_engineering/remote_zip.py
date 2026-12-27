"""Read members of a large ZIP held in R2 without downloading it: a seekable, read-only file object over HTTP range
requests (``RangeFile``), so :mod:`zipfile` reads the central directory and single members on demand.

Used by the L1 v3 negative-set builders (ASL Citizen: one 45.9 GB zip; How2Sign: 4 GB shards), which must stream to
private R2 rather than keep bulk data on the Mac.
"""
from __future__ import annotations

import io


class RangeFile(io.RawIOBase):
    """A read-only, seekable view of one object. ``fetch(start, end)`` returns bytes [start, end] inclusive."""

    def __init__(self, fetch, size: int, block: int = 1 << 20):
        self._fetch, self._size, self._pos, self._block = fetch, int(size), 0, block
        self._cache = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def _block_bytes(self, k: int) -> bytes:
        if k not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            start = k * self._block
            end = min(self._size, start + self._block) - 1
            self._cache[k] = self._fetch(start, end) if end >= start else b""
        return self._cache[k]

    def read(self, n: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if n is None or n < 0:
            n = self._size - self._pos
        n = min(n, self._size - self._pos)
        out = bytearray()
        while n > 0:
            k, off = divmod(self._pos, self._block)
            chunk = self._block_bytes(k)[off:off + n]
            if not chunk:
                break
            out += chunk
            self._pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def r2_range_file(s3, bucket: str, key: str) -> RangeFile:
    size = s3.head_object(Bucket=bucket, Key=key)["ContentLength"]

    def fetch(start, end):
        return s3.get_object(Bucket=bucket, Key=key, Range=f"bytes={start}-{end}")["Body"].read()
    return RangeFile(fetch, size)


__all__ = ["RangeFile", "r2_range_file"]
