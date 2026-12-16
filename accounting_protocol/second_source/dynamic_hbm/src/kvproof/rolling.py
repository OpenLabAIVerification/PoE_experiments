"""Generate historical openings while old positions are being overwritten.

The CPU consumer is part of the serving side. It receives hash nodes, logical
placement and the selected indices, never raw KV. The independent replayer uses
the original witness transcript to decide which rows the proof must cover.
"""

from __future__ import annotations

import socket
import struct
import subprocess
import sys
from array import array
from dataclasses import dataclass

import msgspec
from blake3 import blake3

from .history import SlotAudit
from .opening import index_bytes, prove_indexed
from .witness import recv_exact


@dataclass(slots=True)
class Source:
    count: int
    remaining: int
    root: bytes
    nodes: bytes
    wanted: set[int] | None = None


class RollingIndex:
    def __init__(self, header, key, *, on_sample=False):
        self.mapping = SlotAudit(header)
        self.capacity = header["blocks"] * header["block_size"]
        self.key = key
        self.on_sample = on_sample
        self.owners = array("Q", [0]) * self.capacity
        self.sources = {}
        self.output = {}
        self.rows = self.index_total = self.checked = self.step = self.opened = 0
        self.size = self.peak = self.transient = self.peak_steps = 0
        self.done = False

    def _emit(self, step, source):
        root, proof = prove_indexed(self.key, source.count, source.nodes, sorted(source.wanted))
        if root != source.root:
            raise ValueError(f"source digest mismatch at {step}")
        self.output[step] = struct.pack("<QI", step, len(proof)) + proof

    def retire(self, step):
        old = self.sources.pop(step)
        self.size -= len(old.nodes)
        if old.wanted:
            if not self.on_sample:
                self._emit(step, old)
            elif step not in self.output:
                raise ValueError("unopened source")
            self.opened += len(old.wanted)

    def update(self, event, digest, nodes, selected):
        if self.done or event["step"] != self.step + 1 or self.step >= 0xFFFFFFFF:
            raise ValueError("unexpected step")
        if event["clear"] or event["restore"] or event.get("load") or event.get("store"):
            raise ValueError("rolling index supports only startup fill and retained writes")
        self.step += 1
        slots = self.mapping.destinations(event)
        count = len(slots)
        if len(digest) != 32 or len(nodes) != index_bytes(count):
            raise ValueError("inconsistent digest or index size")
        if count:
            self.rows += count
            self.index_total += len(nodes)
            self.transient = max(self.transient, self.size + len(nodes))
            current = self.step << 32
            for offset, slot in enumerate(slots):
                if not 0 <= slot < self.capacity:
                    raise ValueError("slot outside declared pool")
                previous = self.owners[slot] >> 32
                if previous:
                    if previous == self.step:
                        raise ValueError("duplicate physical slot in update")
                    source = self.sources[previous]
                    source.remaining -= 1
                    if source.remaining == 0:
                        self.retire(previous)
                self.owners[slot] = current | offset
            self.sources[self.step] = Source(count, count, digest, nodes)
            self.size += len(nodes)
            self.peak = max(self.peak, self.size)
            self.peak_steps = max(self.peak_steps, len(self.sources))
        if selected:
            self.checked += 1
            if len(set(selected)) != len(selected):
                raise ValueError("duplicate selection")
            dirty = set()
            for slot in selected:
                if not 0 <= slot < self.capacity:
                    raise ValueError("requested slot outside declared pool")
                owner = self.owners[slot]
                if owner:
                    source = self.sources[owner >> 32]
                    if source.wanted is None:
                        source.wanted = set()
                    offset = owner & 0xFFFFFFFF
                    if offset not in source.wanted:
                        source.wanted.add(offset)
                        if self.on_sample:
                            dirty.add(owner >> 32)
            # The next query can add more rows from this same update. Only
            # replace the affected union proofs, once per source per query.
            for step in sorted(dirty):
                self._emit(step, self.sources[step])

    def finish(self):
        if self.done or self.mapping.tables:
            raise ValueError("unreleased request or duplicate closure")
        self.done = True
        for step in list(self.sources):
            self.retire(step)
        if self.size:
            raise ValueError("unreleased source")
        proof = b"".join(self.output[step] for step in sorted(self.output))
        return dict(
            steps=self.step,
            updates=self.rows,
            sparse_probes=self.checked,
            index_bytes=self.index_total,
            last_writer_peak_bytes=self.peak,
            last_writer_before_eviction_peak_bytes=self.transient,
            last_writer_peak_source_steps=self.peak_steps,
            owner_table_bytes=len(self.owners) * self.owners.itemsize,
            unique_opened_rows=self.opened,
            opened_writer_steps=len(self.output),
            framed_bytes=len(proof),
            proof_file_blake3=blake3(proof).hexdigest(),
        ), proof


# The consumer is local and untrusted, like the serving process. The socket
# imposes backpressure, and the timed serving run includes draining the queue.
INIT = struct.Struct("<QI32s")
MESSAGE = struct.Struct("<III32s")
DELIVERY = struct.Struct("<IQ")


def consume(fd, on_sample=False):
    with socket.socket(fileno=fd) as peer:
        blocks, size, key = INIT.unpack(recv_exact(peer, INIT.size))
        rolling = RollingIndex({"blocks": blocks, "block_size": size}, key, on_sample=on_sample)
        peer.sendall(b"R")
        while True:
            n, m, k, digest = MESSAGE.unpack(recv_exact(peer, MESSAGE.size))
            if not n:
                break
            event = msgspec.json.decode(recv_exact(peer, n))
            selected = msgspec.json.decode(recv_exact(peer, m)) if m else None
            nodes = recv_exact(peer, k)
            rolling.update(event, digest, nodes, selected)
        stats, wire = rolling.finish()
        report = msgspec.json.encode(stats)
        peer.sendall(DELIVERY.pack(len(report), len(wire)) + report)
        peer.sendall(wire)


class ProofWorker:
    def __init__(self, header, key, *, on_sample=False):
        self.sock, child = socket.socketpair()
        self.sock.settimeout(60)
        with child:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "kvproof.rolling", str(child.fileno()), str(int(on_sample))],
                pass_fds=(child.fileno(),),
            )
        try:
            self.sock.sendall(INIT.pack(header["blocks"], header["block_size"], key))
            if recv_exact(self.sock, 1) != b"R":
                raise RuntimeError("no response from proof worker")
        except BaseException:
            self.abort()
            raise

    def push(self, event_bytes, digest, nodes, selected):
        ids = msgspec.json.encode(selected) if selected else b""
        header = MESSAGE.pack(len(event_bytes), len(ids), len(nodes), digest)
        self.sock.sendall(header + event_bytes + ids + nodes)

    def finish(self):
        try:
            self.sock.sendall(bytes(MESSAGE.size))
            n, m = DELIVERY.unpack(recv_exact(self.sock, DELIVERY.size))
            stats = msgspec.json.decode(recv_exact(self.sock, n))
            proof = bytes(recv_exact(self.sock, m))
            if (
                stats["framed_bytes"] != len(proof)
                or stats["proof_file_blake3"] != blake3(proof).hexdigest()
            ):
                raise RuntimeError("proof worker returned inconsistent proofs")
            return stats, proof
        finally:
            self.sock.close()

    def close(self):
        if self.process.wait(timeout=15):
            raise RuntimeError("proof worker failed")

    def abort(self):
        self.sock.close()
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=15)


if __name__ == "__main__":
    consume(int(sys.argv[1]), len(sys.argv) > 2 and bool(int(sys.argv[2])))
