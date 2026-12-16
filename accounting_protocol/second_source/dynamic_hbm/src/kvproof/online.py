"""Measured hot path. The full-pool validation oracle is never constructed here."""

from __future__ import annotations

from pathlib import Path

import msgspec
import torch
from blake3 import blake3

from .kvhash import KVHasher
from .ledger import derive, encode, start
from .opening import INDEX_FORMAT, index_bytes
from .record import header_for, pool


def make_manifest(llm, requests, config, mode, fill="test"):
    import os

    import vllm

    cc = llm.llm_engine.vllm_config.compilation_config
    runtime = dict(
        graph=str(cc.cudagraph_mode),
        graph_sizes=list(cc.cudagraph_capture_sizes or []),
        device=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        batch_invariant=os.environ.get("VLLM_BATCH_INVARIANT", "0"),
        backend=config.get("backend", "FLASH_ATTN"),
        async_scheduling=False,
    )
    return dict(
        runtime=runtime,
        profile="qwen3-4b-bf16-v1",
        model_revision=Path(os.environ["POE_MODEL"]).name,
        header=header_for(pool(llm), bool(config.get("offload_gib"))),
        config=config,
        requests=[r.public() for r in requests],
        mode=mode,
        fill=fill,
        vllm=vllm.__version__,
        torch=str(torch.__version__),
    )


def completing_rows(writes, size=16):
    """Row of the last token of each block completed by a contiguous write."""
    rows = []
    cursor = 0
    for _, pos, n in writes:
        skip = size - 1 - pos % size
        if n > skip:
            rows.extend(range(cursor + skip, cursor + n, size))
        cursor += n
    return rows


class Online:
    """Commit a time-stamped event, accepted tokens, and optional content.

    The exported history is canonical JSONL of [event, accepted, digest_hex].
    A verifier can recompute roots from that log and the manifest. The root
    of each step is available to an external witness at settle(). Timings
    include encoding into RAM and root calculation, not network or disk I/O.
    """

    def __init__(self, layers, manifest, *, collect_index=True):
        self.layers = layers
        self.manifest = manifest
        self.mode = manifest["mode"]
        if self.mode not in ("meta", "write", "seal"):
            raise ValueError("invalid commitment policy")
        if manifest["header"]["format"] != "kvtrace1":
            raise ValueError("unfenced connector transfers are outside the measured path")
        self.root = start(manifest)
        self.key = derive("update", self.root)
        self.empty = blake3(key=self.key).digest()
        cfg = manifest["config"]
        self.hasher = KVHasher(layers, self.key, cfg["tokens"] + 15 * cfg["batch"])
        self.flag = torch.zeros((), device="cuda", dtype=torch.int32)
        self.index = None
        self.copy_size = 32
        self.rolling = False
        self.worker = self.proof_stats = self.proofs = None
        if "opening_index" in manifest:
            if manifest["opening_index"] != INDEX_FORMAT or self.mode != "write":
                raise ValueError("the row index requires every-write hashing")
            if collect_index:
                if manifest.get("rolling"):
                    if manifest.get("padding") != "start" or not manifest.get("probe"):
                        raise ValueError("the rolling index requires probes and startup fill")
                    self.rolling = True
                else:
                    self.index = bytearray()
        self.indexed = self.rolling or self.index is not None
        host_size = 32 + (index_bytes(cfg["tokens"]) if self.indexed else 0)
        self.host = torch.empty(host_size, dtype=torch.uint8, pin_memory=True)
        self.view = self.host.numpy()
        self.copied = torch.cuda.Event()
        self.pending = False
        self.expansion = torch.arange(-15, 1, device="cuda", dtype=torch.int64)
        self.rows = torch.empty(cfg["tokens"], dtype=torch.long, pin_memory=True)
        self.rows_np = self.rows.numpy()
        self.log = bytearray()
        self.serial = msgspec.json.Encoder(order="sorted").encode
        self.updates = self.selected = self.launches = 0
        self.published = False
        self.observer = None

    def start_worker(self):
        if self.rolling:
            from .rolling import ProofWorker

            self.worker = ProofWorker(
                self.manifest["header"], self.key, on_sample=self.manifest.get("on_sample", False)
            )

    def abort_worker(self):
        if self.worker is not None:
            self.worker.abort()

    def finalize(self):
        if self.pending or self.flag.item():
            raise ValueError("incomplete or invalid KV commitment")
        if self.rolling:
            self.proof_stats, self.proofs = self.worker.finish()
            if self.proof_stats["updates"] != self.updates:
                raise ValueError("missing writes in proof worker")
        self.published = True

    def after_forward(self, event, slots):
        self.updates += slots.numel()
        if self.mode == "meta" or slots.numel() == 0:
            return
        if self.mode == "seal":
            ends = completing_rows(event["write"])
            if not ends:
                return
            self.rows_np[: len(ends)] = ends
            idx = self.rows[: len(ends)].to(device="cuda", non_blocking=True)
            slots = (slots.index_select(0, idx)[:, None] + self.expansion).flatten()
        self.selected += slots.numel()
        self.launches += 1
        if not self.indexed:
            result = self.hasher.digest(slots, status=self.flag)
            self.host.copy_(result, non_blocking=True)
        else:
            result = self.hasher.digest(slots, status=self.flag, with_index=True)
            self.copy_size = result.numel()
            self.host[: self.copy_size].copy_(result, non_blocking=True)
        self.copied.record()
        self.pending = True

    def settle(self, event, accepted):
        event_bytes, accepted_bytes = self.serial(event), self.serial(accepted)
        nodes = b""
        if self.pending:
            self.copied.synchronize()
            if not self.indexed:
                digest = self.view.tobytes()
            else:
                digest = self.view[:32].tobytes()
                if self.rolling:
                    nodes = self.view[32 : self.copy_size].tobytes()
                else:
                    self.index.extend(memoryview(self.view)[32 : self.copy_size])
            self.pending = False
        else:
            digest = self.empty
        self.last_digest = digest
        self.root = derive("step", self.root, event_bytes, accepted_bytes, digest)
        selected = self.observer.publish(event["step"], self.root) if self.observer else None
        if self.rolling:
            self.worker.push(event_bytes, digest, nodes, selected)
        self.log.extend(
            b"["
            + event_bytes
            + b","
            + accepted_bytes
            + b',"'
            + digest.hex().encode("ascii")
            + b'"]\n'
        )

    def validate(self):
        if not self.published:
            self.finalize()
        stats = dict(
            root=self.root.hex(),
            updates=self.updates,
            hashed=self.selected,
            launches=self.launches,
            log_bytes=len(self.log),
        )

        if self.rolling:
            self.worker.close()
            stats.update(rolling=self.proof_stats)
        if self.index is not None:
            stats.update(index_bytes=len(self.index), index_blake3=blake3(self.index).hexdigest())
        return stats

    def export(self, out):
        if not self.published:
            raise ValueError("validate before exporting")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        if self.rolling:
            (out / "openings.bin").write_bytes(self.proofs)
        if self.index is not None:
            (out / "index.bin").write_bytes(self.index)
        (out / "manifest.json").write_bytes(encode(self.manifest) + b"\n")
        (out / "steps.jsonl").write_bytes(self.log)
        (out / "anchor.txt").write_text(self.root.hex() + "\n")
        with (out / "trace.jsonl").open("wb") as file:
            file.write(encode(self.manifest["header"]) + b"\n")
            for line in self.log.splitlines():
                event, _, _ = msgspec.json.decode(line)
                file.write(encode(event) + b"\n")
