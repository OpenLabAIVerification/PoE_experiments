"""Expensive validation mode. The prover's normal path must not use this oracle."""

import os
import time
from contextlib import contextmanager

import torch
from blake3 import blake3

from .ledger import challenge, derive, start, step_root
from .record import attention_layers, header_for, pool, snapshot
from .replay import Replay


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def differing(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("oracle shape mismatch")
    # Compare raw words, including signed zeros and any NaN encodings.
    return torch.ne(x.view(torch.int16), y.view(torch.int16)).count_nonzero().item()


@contextmanager
def synchronized_dma(enabled):
    """Validation barrier for the pinned SimpleCPUOffloadConnector only.

    Worker submission is delegated to a thread. Global device synchronization
    alone can race submission. Wait for publication of this job's own event,
    then for the transfer, and let the normal manager consume the same event.
    """
    if not enabled:
        yield
        return
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    worker = get_kv_transfer_group().worker_handler
    backend = worker._backend
    original = backend.launch_copy

    def blocking(src, dst, is_store, event_idx, events_list, wait_event=None):
        original(src, dst, is_store, event_idx, events_list, wait_event)
        deadline = time.monotonic() + 10
        while not events_list or events_list[-1][0] != event_idx:
            if time.monotonic() > deadline:
                raise TimeoutError("KV connector failed to publish DMA event")
            time.sleep(0.00005)
        events_list[-1][1].synchronize()

    backend.launch_copy = blocking
    try:
        yield
    finally:
        backend.launch_copy = original


class Oracle:
    """Tap input K/V immediately before scatter and index by logical writer.

    The history has no physical placement information except for initial fill.
    Only the CPU Replay object maps from a slot to the expected history row.
    """

    def __init__(self, llm, manifest, *, max_writes=16384, split_every=5, native=True, corpus=None):
        self.layers = pool(llm)
        self.modules = attention_layers(llm)
        self.manifest = manifest
        self.header = header_for(self.layers, bool(manifest["config"].get("offload_gib")))
        self.rp = Replay(self.header)
        self.n = len(self.rp.active)
        self.split_every = split_every
        self.step = self.checked = self.inflight = 0
        self.pending = {}
        self.cut_snapshot = self.old_expected = None
        self.h = torch.empty(
            (self.n + max_writes, len(self.layers), 2, 8, 128), dtype=torch.bfloat16, device="cuda"
        )
        self.cursor = self.n
        self.index = {(0, 0, i): i for i in range(self.n)}
        self.splits = []
        self.proofs = []
        self.events = []
        self.native = native
        self.root = start(manifest)
        self.commit_key = derive("update", self.root)
        if native:
            from .kvhash import KVHasher

            self.hasher = KVHasher(self.layers, self.commit_key, manifest["config"]["tokens"])
        self.padding = None
        if manifest.get("padding"):
            from .padding import Padding

            self.padding = Padding(self.layers, manifest, corpus=corpus)
        self.initialize()

    def initialize(self):
        # A reproducible, finite BF16 test sentinel. It is intentionally easy
        # to regenerate, so this is not evidence that filler occupies space.
        init = self.h[: self.n]
        if self.padding:
            from .kvfill import reference_slot

            self.padding.initialize()
            for base in range(0, self.n, 64):
                count = min(64, self.n - base)
                rows = bytearray().join(
                    (
                        self.padding.corpus.reference_slot(slot)
                        if self.padding.corpus is not None
                        else reference_slot(slot, self.padding.key)
                    )
                    for slot in range(base, base + count)
                )
                target = init[base : base + count]
                target.copy_(torch.frombuffer(rows, dtype=torch.bfloat16).reshape_as(target))
        else:
            gen = torch.Generator(device="cuda").manual_seed(self.manifest["fill_seed"])
            init.view(torch.uint8).random_(0, 126, generator=gen)
            for i, layer in enumerate(self.layers):
                layer.copy_(init[:, i].unflatten(0, layer.shape[:2]))
        if differing(snapshot(self.layers), init):
            raise AssertionError("initialization error")
        self.old_expected = init

    @contextmanager
    def installed(self):
        original = []
        for i, layer in enumerate(self.modules):
            fn = layer.impl.do_kv_cache_update
            original.append(fn)

            def capture(module, key, value, cache, slots, i=i, fn=fn):
                n = slots.numel()
                if i in self.pending or len(self.pending) != i:
                    raise RuntimeError("expected ordered, single KV update per layer")
                if self.cursor + n > self.h.size(0):
                    raise RuntimeError("increase oracle history budget")
                source = self.h[self.cursor : self.cursor + n, i]
                source[:, 0].copy_(key[:n])
                source[:, 1].copy_(value[:n])
                self.pending[i] = n
                result = fn(module, key, value, cache, slots)
                if self.split_every and self.step % self.split_every == 0:
                    cut = 1 + (self.step // self.split_every * 11 + 6) % (len(self.layers) - 1)
                    if i + 1 == cut:
                        self.cut_snapshot = (cut, snapshot(self.layers))
                return result

            layer.impl.do_kv_cache_update = capture
        try:
            with synchronized_dma(self.header["format"] == "kvtrace2"):
                yield
        finally:
            for layer, fn in zip(self.modules, original, strict=True):
                layer.impl.do_kv_cache_update = fn

    def after_forward(self, event, slots):
        n = len(slots)
        if n and (len(self.pending) != len(self.layers) or set(self.pending.values()) != {n}):
            raise RuntimeError("missing a layer's KV sources")
        self.slots = slots.tolist()
        self.pending.clear()
        if self.native:
            self.digest = raw(self.hasher.digest(slots))

    def expected(self):
        idx = [self.index[tuple(row)] for row in self.rp.owners.tolist()]
        return self.h.index_select(0, torch.tensor(idx, device="cuda", dtype=torch.long))

    def settle(self, event, accepted):
        if "load" in event:
            torch.cuda.synchronize()  # settle all connector DMA streams for audit
        self.events.append(event)
        self.step += 1
        self.rp.apply(event)
        begin = self.cursor
        for r, pos, n in event["write"]:
            for j in range(pos, pos + n):
                self.index[self.step, r, j] = self.cursor
                self.cursor += 1
        if self.cursor != begin:
            if len(self.slots) != self.cursor - begin:
                raise AssertionError("slot count mismatch")
            owners = self.rp.owners[self.slots].tolist()
            if [self.index[tuple(row)] for row in owners] != list(range(begin, self.cursor)):
                raise AssertionError("worker slot mapping disagrees with placement replay")
        update = raw(self.h[begin : self.cursor])
        digest = blake3(update, key=self.commit_key).digest()
        if self.native and self.cursor != begin and digest != self.digest:
            raise AssertionError("GPU digest disagrees with CPU hash over logical source KV")
        expected = self.expected()
        actual = snapshot(self.layers)
        mismatches = differing(actual, expected)
        if mismatches:
            raise AssertionError(f"step {self.step} disagreed on {mismatches} BF16 words")
        self.checked += actual.numel() * 2
        if event.get("load"):
            self.cut_snapshot = None  # no ordering claim about an overlapping DMA
        if self.cut_snapshot is not None:
            cut, snap = self.cut_snapshot
            for block in event["clear"]:
                lo = block * 16
                self.old_expected[lo : lo + 16].copy_(self.h[lo : lo + 16])
            if differing(snap[:, :cut], expected[:, :cut]) or differing(
                snap[:, cut:], self.old_expected[:, cut:]
            ):
                raise AssertionError("in-flight ownership split failed")
            self.splits.append([self.step, cut])
            self.inflight += snap.numel() * 2
            self.cut_snapshot = None
        self.old_expected = expected
        self.root = step_root(self.root, event, accepted, digest)
        # Fresh local test nonce, sampled after committing the observed step.
        nonce = os.urandom(32)
        key, chosen = challenge(self.root, nonce, self.n, min(16, self.n))
        ids = torch.tensor(chosen, device="cuda", dtype=torch.long)
        cpu = blake3(raw(expected[ids]), key=key).digest()
        if self.native:
            from .kvhash import KVHasher

            reply = raw(KVHasher(self.layers, key, len(chosen)).digest(ids))
        else:
            reply = blake3(raw(actual[ids]), key=key).digest()
        if reply != cpu:
            raise AssertionError("readback failed")
        self.proofs.append(
            dict(
                accepted=accepted,
                digest=digest.hex(),
                root=self.root.hex(),
                nonce=nonce.hex(),
                reply=reply.hex(),
                count=len(chosen),
            )
        )
