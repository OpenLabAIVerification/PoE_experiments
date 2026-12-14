"""Untimed, independent integer evaluation using a native-order image or private read tape."""

import ctypes as c

import numpy as np

from .device import P, U, library
from .spec import NAMES, ROW


def interpret(
    image, slots, recipe, seed, *, read=False, gathered=False, products=False, route=True
):
    size = recipe.payload(slots)
    if type(seed) is not bytes or len(seed) != 32:
        raise ValueError("invalid seed")
    if type(gathered) is not bool or type(read) is not bool:
        raise TypeError("mode must be a bool")
    if read and products:
        raise ValueError("no products on control path")
    data = np.frombuffer(image, dtype=np.uint8)
    if data.size != (size if gathered else slots * ROW):
        raise ValueError("wrong input size")
    n = size // (128 * recipe.width)
    trace = np.empty((n if route else 0, recipe.width), dtype=np.uint32)
    fp = np.empty((n if products else 0, 32, 4), dtype=np.uint32)
    out = np.empty((recipe.lanes, 2), dtype=np.uint64)
    run = library("reference.cpp").interpret
    run.restype = None
    run.argtypes = [P, U, P, U, U, U, U, P, P, P, c.c_bool, c.c_bool]
    run(
        data.ctypes.data,
        slots,
        seed,
        NAMES.index(recipe.pattern),
        recipe.width,
        recipe.steps,
        recipe.lanes,
        out.ctypes.data,
        trace.ctypes.data if route else None,
        fp.ctypes.data if products else None,
        read,
        gathered,
    )
    return out.tobytes(), trace, fp
