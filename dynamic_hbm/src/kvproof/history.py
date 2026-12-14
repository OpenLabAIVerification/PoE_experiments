"""Reconcile sampled values with their historical update commitments.

Planning is offline. The original process supplies event hashes and raw-read
digests only. During replay, one independently executing engine plays two roles
to measure the cost of constructing and checking each selective opening.
"""

from __future__ import annotations

import struct
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from blake3 import blake3

from .ledger import Selector, derive, start
from .opening import ROW, GroupExporter, prove, verify
from .probes import load_blind, reply_key
from .replay import Replay


class SlotAudit:
    """Derive each write's physical destination without consulting a CUDA table."""

    def __init__(self, header):
        self.size = header["block_size"]
        self.tables = {}
        self.count = 0

    def destinations(self, event):
        for req in event["release"]:
            del self.tables[req]
        for req, logical, page in event["bind"]:
            table = self.tables.setdefault(req, [])
            if logical != len(table):
                raise ValueError("discontinuous placement")
            table.append(page)
        expected = []
        for rid, pos, count in event["write"]:
            end = pos + count
            while pos < end:
                logical, offset = divmod(pos, self.size)
                physical = self.tables[rid][logical] * self.size + offset
                n = min(end - pos, self.size - offset)
                expected.extend(range(physical, physical + n))
                pos += n
        return expected

    def observe(self, event, actual):
        expected = self.destinations(event)
        if actual != expected:
            raise ValueError(f"GPU slot mapping differs at {event['step']}")
        self.count += len(expected)


class HistoricalReadback:
    """Map every sample back through queued writes, releases and page reuse."""

    def __init__(self, manifest, records, probes):
        if manifest["mode"] != "write" or manifest["padding"] != "start":
            raise ValueError(
                "historical opening profile requires per-write commits and startup fill"
            )
        t = perf_counter()
        self.plan = {}
        self.latest = {}
        self.wanted = defaultdict(set)
        self.values = {}
        self.source_roots = {}
        self.checker = SlotAudit(manifest["header"])
        self.update_key = derive("update", start(manifest))
        self.profile = manifest["probe"].copy()
        self.fill_key = derive("initial padding", start(manifest))
        rp = Replay(manifest["header"])
        selector = Selector.from_manifest(manifest)
        sample = {q["step"]: q for q in probes if q["kind"] == "sample"}
        for event, _, digest in records:
            rp.apply(event)
            if event["write"]:
                self.source_roots[rp.step] = bytes.fromhex(digest)
            if rp.step not in sample:
                continue
            q = sample.pop(rp.step)
            key, slots = selector.draw(bytes.fromhex(q["root"]), bytes.fromhex(q["nonce"]))
            owners = [tuple(row) for row in rp.owners[slots].tolist()]
            self.plan[rp.step] = (key, owners, q["reply"])
            for owner in owners:
                if owner[0]:
                    self.latest[owner] = rp.step
                    self.wanted[owner[0]].add(owner)
        if sample:
            raise ValueError("sample beyond history")
        self.proofs = self.siblings = self.rows = self.checks = self.peak = 0
        self.planning_s = perf_counter() - t
        self.exporter = None
        self.proof_hash = blake3()
        self.wire = None
        self.source = None
        self.ready_steps = set()

    def attach(self, layers, path, *, read_proofs=False):
        self.layers = layers
        if read_proofs:
            self.source = Path(path).open("rb")
        else:
            self.exporter = GroupExporter(layers, self.update_key)
            self.wire = Path(path).open("wb")

    def wanted_rows(self, event):
        step = event["step"]
        desired = self.wanted.get(step)
        if not desired:
            return []
        rows = []
        cursor = 0
        # Work scales with the number of requested values and the batch width.
        by_req = defaultdict(list)
        for owner in desired:
            by_req[owner[1]].append(owner)
        for rid, pos, count in event["write"]:
            for owner in by_req.get(rid, ()):
                if pos <= owner[2] < pos + count:
                    rows.append((cursor + owner[2] - pos, owner))
            cursor += count
        if len(rows) != len(desired):
            raise ValueError("sample refers to a value outside its source update")
        return sorted(rows)

    def capture(self, event, slots):
        import torch

        from .oracle import raw
        from .record import slots_of

        self.checker.observe(event, slots.tolist())
        step = event["step"]
        if step not in self.wanted:
            return
        rows = self.wanted_rows(event)
        indices = [i for i, _ in rows]
        selected = slots.index_select(0, torch.tensor(indices, device="cuda", dtype=torch.long))
        raw_rows = raw(slots_of(self.layers, selected))
        groups = self.exporter.export(slots) if self.exporter else None
        self.accept(step, len(slots), rows, groups, raw_rows)

    def accept(self, step, count, rows, groups, raw_rows):
        positions = [pos for pos, _ in rows]
        if self.source is not None:
            # Siblings are supplied by the recording side. Avoid reading
            # or exporting unrelated rows to generate the proof here.
            header = self.source.read(12)
            if len(header) != 12:
                raise ValueError(f"missing historical opening at {step}")
            original, size = struct.unpack("<QI", header)
            if original != step or size % 32 or size > count * 9 * 32:
                raise ValueError("invalid historical proof header")
            siblings = self.source.read(size)
            if len(siblings) != size:
                raise ValueError(f"incomplete historical opening at {step}")
        else:
            root, siblings = prove(self.update_key, groups, positions)
            if root != self.source_roots[step]:
                raise ValueError(f"opening does not address the committed update at {step}")
        if not verify(
            self.source_roots[step], self.update_key, count, positions, raw_rows, siblings
        ):
            raise ValueError(f"incorrect reconstructed row opening at {step}")
        # A compact message, ordered by historical step. Indices are implied
        # by the anchored history, witness transcript and sample definition.
        packet = struct.pack("<QI", step, len(siblings)) + siblings
        self.proof_hash.update(packet)
        if self.wire is not None:
            self.wire.write(packet)
        self.siblings += len(siblings)
        self.proofs += 1
        self.rows += len(rows)
        self.ready_steps.add(step)
        for j, (_, owner) in enumerate(rows):
            self.values[owner] = raw_rows[j * ROW : (j + 1) * ROW]
        self.peak = max(self.peak, len(self.values))

    def check(self, step):
        from .kvfill import reference_slot

        if step not in self.plan:
            return
        key, owners, reply = self.plan[step]
        # Index-only analysis can run without the private opening.
        if not self.checks:
            self.blind = load_blind(self.profile)
        cpu = blake3(key=reply_key(key, self.blind))
        for owner in owners:
            if owner[0]:
                cpu.update(self.values[owner])
                if self.latest[owner] == step:
                    del self.values[owner]
            else:
                cpu.update(reference_slot(owner[2], self.fill_key))
        if cpu.hexdigest() != reply:
            raise ValueError(f"historical readback mismatch at {step}")
        self.checks += 1

    def finalize(self):
        if self.wire is not None:
            self.wire.close()
        if self.source is not None:
            with self.source:
                if self.source.read(1):
                    raise ValueError("surplus historical proofs")
        if (
            self.ready_steps != set(self.wanted)
            or self.checks != len(self.plan)
            or self.rows != len(self.latest)
            or self.values
        ):
            raise ValueError("incomplete historical answer set")
        return dict(
            proof_origin="recorded_index" if self.source is not None else "replayed_rows",
            checked_destinations=self.checker.count,
            matched_sparse_challenges=self.checks,
            opened_writer_steps=self.proofs,
            unique_opened_rows=self.rows,
            peak_buffered_rows=self.peak,
            sibling_bytes=self.siblings,
            framed_bytes=self.siblings + self.proofs * 12,
            proof_file_blake3=self.proof_hash.hexdigest(),
            plan_seconds=self.planning_s,
        )
