"""One-node simulation of incoming KV. The same connector runs on the bare engine.

Only the vLLM connector interface and its scheduler metadata format are reused.
All incoming bytes are from model execution, in the engine's FP8 layout.
"""
import json
from pathlib import Path

import blake3
import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnector

import engine as e

# In-process single worker, also shared by scheduler and workload generator.
host = {}
transfers = []
# Set per step by online.Online (live mode only): the step's received rows in announced order, the chunk size
# (engine.INGRESS_CHUNK), a pause gate, and a list for (step, rows, chunks, CUDA events) of each step's ingress.
step = None


def read_manifest(directory):
    data = json.loads((Path(directory) / "manifest.json").read_text())
    if data["profile"] != e.PROFILE:
        raise ValueError("incoming KV from a different engine profile")
    return data["entries"]


def load_bank(directory, indices, corpus):
    entries = read_manifest(directory)
    for i in sorted(indices):
        if i in host:
            continue
        entry = entries[i]
        n, off = entry["n"], entry["offset"]
        if blake3.blake3(corpus[off:off+n].tobytes()).hexdigest() != entry["prompt"]:
            raise ValueError("incoming prompt differs from local corpus")
        x = torch.empty(e.LAYERS, n, e.SLOT, dtype=torch.uint8, pin_memory=True)
        with (Path(directory) / f"{i}.kv").open("rb") as f:
            if f.readinto(x.numpy()) != x.numel() or f.read(1):
                raise ValueError("invalid KV stream length")
        if blake3.blake3(x.numpy(), max_threads=8).hexdigest() != entry["digest"]:
            raise ValueError("incoming KV stream differs from the prepared source")
        host[i] = x


def receive(kv, source, blocks):
    x = host[source]
    if len(blocks) * e.BS != x.shape[1] or min(blocks) <= 0 or max(blocks) >= e.BLOCKS:
        raise ValueError("bad destination for incoming KV")
    for start, phys, n in e.runs(np.asarray(blocks)):
        e.copy_slots(kv, phys * e.BS, x, start * e.BS, n * e.BS)


def receive_rows(kv, parts, chunk, gate=None):
    """parts: [(source, slots)], the step's received rows in announced order (slots: one per row, whole blocks).
    Copy them chunk by chunk (engine.chunks); with gate, gate(k) follows chunk k for k in engine.ingress_gates.
    Resets come before (online.py) and the forward after, on the same stream."""
    xs = []
    for source, slots in parts:
        x = host[source]
        if (len(slots) != x.shape[1] or len(slots) % e.BS or slots.min() < e.BS or slots.max() >= e.BLOCKS * e.BS
                or not (slots.reshape(-1, e.BS) - slots[::e.BS, None] == np.arange(e.BS)).all()
                or slots[0] % e.BS):
            raise ValueError("bad destination for incoming KV")
        xs.append(x)
    lengths = [len(slots) for _, slots in parts]
    gates = e.ingress_gates(sum(lengths), chunk) if gate is not None else range(0)
    for k, pieces in e.chunk_pieces(lengths, chunk):
        for p, lo, hi in pieces:
            for i, phys, n in e.runs(parts[p][1][lo:hi]):
                e.copy_slots(kv, phys, xs[p], lo + i, n)
        if k in gates:
            gate(k)


def check_pull(plan, meta):
    """Reconcile the connector with the prepared copy before opening the step."""
    parts = plan["parts"]
    if (meta.sources.keys() != meta.reqs_to_fill.keys() or len(meta.sources) != len(parts)
            or any(not blocks or len(blocks)*e.BS != n for ((blocks,), n) in meta.reqs_to_fill.values())):
        raise ValueError("inconsistent import metadata")
    prepared = plan["prepared"]
    if not parts:
        if prepared is not None:
            raise ValueError("unannounced copy")
        return
    slots, lengths, inputs = prepared
    if (lengths != [len(s) for _, s in parts] or len(slots) != sum(lengths)
            or inputs != [plan["pull"].inputs[k] for k, _ in parts]+[(None, 0)]):
        raise ValueError("inconsistent prepared sources")
    start = 0
    for _, s in parts:
        if not np.array_equal(s, slots[start:start+len(s)]):
            raise ValueError("inconsistent prepared slots")
        start += len(s)


class HostKVConnector(DecodeBenchConnector):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.sources = {}

    def register_kv_caches(self, kv_caches):
        self.kv = e.pool_view(kv_caches)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if num_computed_tokens or request.num_preemptions:
            raise ValueError("this workload admits each request once without local prefix hits")
        source = (request.kv_transfer_params or {}).get("source")
        return (0 if source is None else host[source].shape[1]), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens:
            rid = request.request_id
            source = request.kv_transfer_params["source"]
            n = num_external_tokens
            if n != host[source].shape[1] or n % e.BS or n >= request.num_tokens:
                raise ValueError("incoming KV must be a whole-block prefix")
            ids = [b.block_id for b in blocks.blocks[0][:n // e.BS]]
            self.connector_scheduler._pending_fills[rid] = ((ids,), n)
            self.sources[rid] = source

    def build_connector_meta(self, scheduler_output):
        m = super().build_connector_meta(scheduler_output)
        m.sources, self.sources = self.sources, {}
        return m

    def start_load_kv(self, forward_context, **kwargs):
        global step
        m = self._connector_metadata
        if step is None:            # bare and control modes: no announcement, no gates
            for rid, ((blocks,), n) in m.reqs_to_fill.items():
                receive(self.kv, m.sources[rid], blocks)
                transfers.append((m.sources[rid], n))
            return
        plan, step = step, None
        if plan.get("pull") is not None:
            check_pull(plan, m)
        # Copy exactly what the step announced, in its row order: the same sources and blocks as the scheduler's.
        fills = {int(blocks[0]): (m.sources[rid], list(blocks)) for rid, ((blocks,), n) in m.reqs_to_fill.items()}
        if len(fills) != len(plan["parts"]) or any(
                fills.get(int(slots[0]) // e.BS) != (source, (slots[::e.BS] // e.BS).tolist())
                for source, slots in plan["parts"]):
            raise ValueError("incoming KV differs from the announced rows")
        if plan["parts"]:
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            if plan.get("pull") is not None:
                plan["dispatch"].load()
            ev[0].record()
            if plan.get("pull") is None:
                receive_rows(self.kv, plan["parts"], plan["chunk"], plan["gate"])
            else:
                plan["pull"].receive(self.kv, plan["prepared"], plan["chunk"], plan["gate"])
            ev[1].record()
            rows = sum(len(slots) for _, slots in plan["parts"])
            plan["log"].append((plan["t"], rows, len(e.chunks(rows, plan["chunk"])), ev))
        for source, slots in plan["parts"]:
            transfers.append((source, len(slots)))
