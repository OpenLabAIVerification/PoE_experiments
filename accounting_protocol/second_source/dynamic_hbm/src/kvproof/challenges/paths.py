"""Keyed BLAKE3 over whole KiB chunks. IDs and sizes come from the relying party."""

import ctypes as c
from dataclasses import dataclass

import numpy as np
from blake3 import blake3

from .device import P, U, library


def ids_in_range(ids, size):
    arr = np.asarray(ids)
    if (
        type(size) is not int
        or not 2 <= size < 2**32
        or arr.dtype.kind not in "ui"
        or arr.ndim != 1
        or not 0 < len(arr) <= size
        or arr[0] < 0
        or arr[-1] >= size
        or not np.all(arr[1:] > arr[:-1])
    ):
        raise ValueError("chunk IDs must be sorted, unique and in range")
    return np.ascontiguousarray(arr, dtype="<u4")


def leaves(key, data, ids):
    if type(key) is not bytes or len(key) != 32:
        raise ValueError("wrong BLAKE3 key")
    if (
        not isinstance(ids, np.ndarray)
        or ids.dtype != np.dtype("<u4")
        or ids.ndim != 1
        or not ids.flags.c_contiguous
        or not 1 <= len(ids) < 2**32
    ):
        raise ValueError("need a contiguous vector of 32-bit chunk IDs")
    raw = np.frombuffer(data, np.uint8)
    if raw.size != 1024 * len(ids):
        raise ValueError("wrong opening size")
    cv = np.empty((len(ids), 32), np.uint8)
    fn = library("paths.cpp").chunk_cvs
    fn.argtypes = [P, P, U, P, P]
    fn.restype = None
    fn(raw.ctypes.data, ids.ctypes.data, len(ids), key, cv.ctypes.data)
    return cv


def parents(key, pairs, root):
    if (
        type(key) is not bytes
        or len(key) != 32
        or not isinstance(pairs, np.ndarray)
        or pairs.dtype != np.uint8
        or pairs.ndim != 2
        or pairs.shape[1] != 32
        or not pairs.flags.c_contiguous
        or len(pairs) // 2 >= 2**32
    ):
        raise ValueError("bad parent input")
    cv = np.empty((len(pairs) // 2, 32), np.uint8)
    fn = library("paths.cpp").parent_cvs
    fn.argtypes = [P, U, P, P, c.c_bool]
    fn.restype = None
    fn(pairs.ctypes.data, len(cv), key, cv.ctypes.data, root)
    return cv


def siblings(idx, n):
    """IDs in the complement required at this level, in canonical order."""
    peer = idx ^ np.uint32(1)
    # Both siblings, if present, must be consecutive in the sorted list.
    seen = (idx[:-1] % 2 == 0) & (idx[1:] == idx[:-1] + 1)
    missing = peer < n
    missing[:-1] &= ~seen
    missing[1:] &= ~seen
    return peer[missing]


@dataclass(frozen=True)
class Opening:
    payload: bytes
    siblings: bytes

    def verify(self, key, size, ids, expected):
        idx = ids_in_range(ids, size)
        cv = leaves(key, self.payload, idx)
        auth = np.frombuffer(self.siblings, np.uint8).reshape(-1, 32)
        while size > 1:
            missing = siblings(idx, size)
            if len(auth) < len(missing):
                raise ValueError("missing siblings")
            next_idx = np.unique(idx // 2)
            pairs = np.empty((len(next_idx) * 2, 32), np.uint8)
            pairs[2 * np.searchsorted(next_idx, idx // 2) + idx % 2] = cv
            pairs[2 * np.searchsorted(next_idx, missing // 2) + missing % 2] = auth[: len(missing)]
            auth = auth[len(missing) :]
            carry = size % 2 and idx[-1] == size - 1
            if carry:
                cv = np.concatenate((parents(key, pairs[:-2], False), pairs[-2:-1]))
            else:
                cv = parents(key, pairs, size == 2)
            idx, size = next_idx, (size + 1) // 2
        if auth.size or cv.tobytes() != expected:
            raise ValueError("invalid private opening")


class Tree:
    def __init__(self, data, key, expected):
        n = len(data) // 1024
        if not 2 <= n < 2**32 or n * 1024 != len(data):
            raise ValueError("need at least two complete chunks")
        self.raw = np.frombuffer(data, np.uint8).reshape(n, 1024)
        cv = leaves(key, data, np.arange(n, dtype="<u4"))
        self._build(cv, key)
        if self.root != expected or blake3(data, key=key).digest() != expected:
            raise ValueError("source tree root mismatch")

    @classmethod
    def from_cvs(cls, cv, key):
        """Build from a stream of leaf hashes. Caller checks the root before opening."""
        if len(cv) < 2:
            raise ValueError("need at least two BLAKE3 chunk CVs")
        tree = cls.__new__(cls)
        tree.raw = None
        tree._build(cv, key)
        return tree

    def _build(self, cv, key):
        self.levels = [cv]
        while len(cv) > 1:
            above = parents(key, cv, len(cv) == 2)
            cv = np.concatenate((above, cv[-1:])) if len(cv) % 2 else above
            self.levels.append(cv)
        self.root = cv.tobytes()

    def auth(self, ids):
        idx = ids_in_range(ids, len(self.levels[0]))
        packets = []
        for level in self.levels[:-1]:
            packets.append(level[siblings(idx, len(level))].tobytes())
            idx = np.unique(idx // 2)
        return b"".join(packets)

    def open(self, ids):
        if self.raw is None:
            raise ValueError("payloads are external to this tree")
        idx = ids_in_range(ids, len(self.raw))
        auth = self.auth(idx)
        return Opening(self.raw[idx].tobytes(), auth)

    def branch(self, index, height):
        """For fixed-size ZK witnesses. An absent sibling is padded with zeros."""
        if not 0 <= index < len(self.levels[0]) or height < len(self.levels) - 1:
            raise ValueError("out of range or path too short")
        auth = []
        for level in self.levels[:-1]:
            peer = index ^ 1
            auth.append(level[peer].tobytes() if peer < len(level) else bytes(32))
            index //= 2
        return b"".join(auth + [bytes(32)] * (height - len(auth)))
