"""An issuer-selected scope over the same committed image. Only one reply per nonce."""

from copy import copy

import numpy as np
import torch

from .engine import BIG, BULK, Image
from .kv_study import KV_BYTES, phases

LAW = "scope/v1:nonce[0]&1=0:joint,1:kv+pad"
SCOPES = ("joint", "dynamic")
LABELS = ("bulk", "scatter", "chunk_c2")


def route(nonce):
    if not isinstance(nonce, bytes) or len(nonce) != 32:
        raise ValueError("need a 32-byte nonce")
    return SCOPES[nonce[0] & 1]


def schedule(reference):
    """The same breakpoints as the first placement experiment, with reversed pairs."""
    base = phases()
    if reference:
        return [(i, "local") for i, _ in base]
    other = {"host": "local", "local": "host"}
    return [(i, other[tag]) for i, tag in base[:-1]] + [base[-1]]


def attach(img, *, rebuild):
    if "scope_law" in img.profile:
        raise ValueError("already attached")
    engine = Routed(img, rebuild=rebuild)
    img.profile["scope_law"] = LAW
    img.engine = engine


class Routed:
    """One view of the indexed lookup per scope. The service serializes all operations."""

    def __init__(self, img, *, rebuild):
        self.joint = engine = img.engine
        self.blind = engine.blind
        table = engine.table
        profile = img.profile
        size = profile["kv"] + profile["pad"]
        start = profile["big"]
        if (
            engine.direct is not None
            or engine.nbytes != profile["total"]
            or profile["kv"] != KV_BYTES
            or profile["order"] != ["large_weights", "kv", "pad", "small_weights"]
            or "kv_layer_order" in profile
            or size % BIG
            or start % BIG
            or table is None
            or table.dtype != torch.int64
            or engine.image.large != (start + size) // 128
        ):
            raise ValueError("require the indexed native image")
        BULK.header(size)
        view = table[start // BIG : (start + size) // BIG]
        tensors = (*img.native, *img.pads)
        if any(not t.is_contiguous() or t.nbytes % BIG for t in tensors):
            raise ValueError("invalid native KV or pad")
        direct = np.concatenate(
            [t.data_ptr() + np.arange(0, t.nbytes, BIG, dtype=np.int64) for t in tensors]
        )
        if len(direct) * BIG != size or not np.array_equal(direct, view.cpu().numpy()):
            raise ValueError("page-table slice and independent tensor addresses disagree")
        # No concurrent queries. The answer buffer, stream, queue, events and all
        # storage handles remain shared. Both calls run the ordinary layout checks.
        self.dynamic = dyn = copy(engine)
        dyn.image = Image.from_buffer_copy(engine.image)
        dyn.nbytes = size
        dyn.table = torch.from_numpy(direct).to(table.device) if rebuild else view
        dyn.image.pages = dyn.table.data_ptr()
        dyn.image.sectors = dyn.image.large = size // 128
        self.rebuilt = rebuild
        self.check_layout()

    def check_layout(self):
        for engine in self.joint, self.dynamic:
            engine.check_layout()
            if (
                engine.image.pages != engine.table.data_ptr()
                or engine.image.sectors * 128 != engine.nbytes
                or engine.blind != self.blind
            ):
                raise ValueError("scope layout changed")

    def run(self, recipe, root, nonce):
        tag = route(nonce)
        target = self.dynamic if tag == "dynamic" else self.joint
        answer = target.run(recipe, root, nonce)
        answer["scope"] = tag
        return answer
