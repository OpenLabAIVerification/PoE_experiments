"""Private correctness control. CPU-only, including SM90 emulation and every address."""

import ctypes as ct

import numpy as np
from blake3 import blake3

from kvproof.ledger import derive

from .engine import KINDS, P, U, library


def emulate(
    recipe,
    nbytes,
    checkpoint,
    nonce,
    blind,
    *,
    data=None,
    fixture=777,
    read=False,
    select=None,
    trace=False,
):
    key = recipe.seed(nbytes, checkpoint, nonce)
    if type(blind) is not bytes or len(blind) != 32:
        raise ValueError("invalid blind")
    buf = None
    if data is not None:
        buf = np.frombuffer(data, dtype=np.uint8)
        if buf.size != nbytes:
            raise ValueError("host image length")
    choices = np.arange(recipe.lanes, dtype="<u4")
    if select is not None:
        if trace and recipe.pattern == "bulk":
            raise ValueError("bulk address order assumes all lanes")
        ids = np.asarray(select)
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "ui"
            or np.any((ids < 0) | (ids >= recipe.lanes))
        ):
            raise ValueError("invalid lanes")
        choices = np.ascontiguousarray(ids, dtype="<u4")
    stride = 0 if read else recipe.stride
    out = np.empty(((recipe.steps // stride if stride else 1), len(choices), 2), dtype="<u8")
    count = recipe.volume(nbytes) // 128
    if select is not None:
        count = count // recipe.lanes * len(choices)
    indices = np.empty(count, dtype="<u4") if trace else None
    run = library("host.cpp").run32
    run.argtypes = [P, ct.c_uint64, P, U, U, U, U, U, U, U, P, U, P, P]
    run.restype = None
    run(
        None if buf is None else buf.ctypes.data,
        fixture,
        key,
        nbytes // 128,
        KINDS.index(recipe.pattern),
        recipe.steps,
        recipe.lanes,
        recipe.slices,
        stride,
        int(read),
        choices.ctypes.data,
        len(choices),
        out.ctypes.data,
        indices.ctypes.data if trace else None,
    )
    records = out.tobytes()
    answer = None
    if select is None:
        answer = (
            records[:32].hex()
            if read
            else blake3(records, key=derive("q32/v1/reply", key, blind)).hexdigest()
        )
    return dict(records=records, answer=answer, indices=indices)
