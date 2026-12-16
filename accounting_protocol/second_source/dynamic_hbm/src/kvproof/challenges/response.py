"""Only the 32-byte reply leaves the prover. Diagnostic traces are private."""

import ctypes as c
from time import perf_counter_ns

import torch
from blake3 import blake3

from ..ledger import derive
from .device import Arena, P, library


def seal(seed, blind, records):
    if type(blind) is not bytes or len(blind) != 32:
        raise ValueError("use a 32-byte blind bound before the nonce")
    return blake3(records, key=derive("arena/v1/answer key", seed, blind)).digest()


class Response(Arena):
    def __init__(self, layers, blind):
        super().__init__(layers)
        self.blind = blind
        self.run = library("answer.cu").kv_answer
        self.run.restype = c.c_char_p
        self.run.argtypes = [P, c.c_int, c.c_int, P, P]

    def measure(self, recipe, root, nonce):
        before = perf_counter_ns()
        seed, records = self._invoke(recipe, root, nonce)
        result = seal(seed, self.blind, records)
        elapsed = perf_counter_ns() - before
        return result, elapsed, self.start.elapsed_time(self.end) * 1e6

    def trace(self, recipe, root, nonce, *, products=False):
        """Untimed. Recompute all sector addresses and optionally every FP32 bit."""
        recipe.payload(self.slots)
        sectors = torch.empty(
            (recipe.lanes, recipe.steps, recipe.width), dtype=torch.int32, device=self.device
        )
        tiles = recipe.payload(self.slots) // (128 * recipe.width)
        fp = torch.empty((tiles if products else 0, 32, 4), dtype=torch.int32, device=self.device)
        run = library("answer.cu").kv_trace
        run.restype = c.c_char_p
        run.argtypes = [P, c.c_int, c.c_int, P, P, P, P]
        saved = self.run
        try:
            self.run = lambda *args: run(*args, sectors.data_ptr(), fp.data_ptr())
            seed, records = self._invoke(recipe, root, nonce)
        finally:
            self.run = saved
        return seal(seed, self.blind, records), bytes(records), sectors, fp
