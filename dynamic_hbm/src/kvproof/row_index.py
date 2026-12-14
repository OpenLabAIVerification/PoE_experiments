"""Generate sibling hashes from the original serving index, without GPU access."""

from __future__ import annotations

import struct

from blake3 import blake3

from .history import HistoricalReadback
from .ledger import derive, start, step_root
from .opening import INDEX_FORMAT, index_bytes, prove_indexed


def extract(manifest, get_records, index, anchor, *, probes=(), destination=None):
    """Check all step digests, emit proofs for sparse probes in source order.

    get_records() returns a fresh iterator over [event, accepted, digest_hex].
    Proof generation uses no raw tensors, prompts, output reconstruction or GPU.
    The verifier still needs its own row values and authenticated witness history.
    """
    if manifest.get("opening_index") != INDEX_FORMAT or manifest["mode"] != "write":
        raise ValueError("the run has no compatible opening index")
    root = start(manifest)
    key = derive("update", root)
    idx_hash = blake3()
    proof_hash = blake3()
    coverage = HistoricalReadback(manifest, get_records(), probes) if probes else None
    opened = issued = length = proof_size = written = steps = 0
    empty = blake3(key=key).digest()
    for event, accepted, digest_hex in get_records():
        steps += 1
        if steps != event["step"]:
            raise ValueError("nonconsecutive index steps")
        original = bytes.fromhex(digest_hex)
        root = step_root(root, event, accepted, original)
        count = sum(n for _, _, n in event["write"])
        if not count:
            if original != empty:
                raise ValueError("digest on an empty update")
            continue
        size = index_bytes(count)
        data = index.read(size)
        if len(data) != size:
            raise ValueError("truncated opening index")
        written += count
        length += size
        idx_hash.update(data)
        wanted = [pos for pos, _ in coverage.wanted_rows(event)] if coverage else []
        # Reconstruct the step root even when it supplies no proof. A fixed
        # first-row path gives the checker the full root for this case.
        actual, siblings = prove_indexed(key, count, data, wanted or [0])
        if actual != original:
            raise ValueError(f"index disagrees with the update digest at {steps}")
        if wanted:
            packet = struct.pack("<QI", steps, len(siblings)) + siblings
            if destination is not None:
                destination.write(packet)
            proof_hash.update(packet)
            proof_size += len(packet)
            opened += len(wanted)
            issued += 1
    if index.read(1) or root.hex() != anchor:
        raise ValueError("incorrect index length or anchor")
    if coverage and (opened != len(coverage.latest) or issued != len(coverage.wanted)):
        raise ValueError("incomplete set of proofs")
    return dict(
        root=anchor,
        steps=steps,
        updates=written,
        index_bytes=length,
        index_blake3=idx_hash.hexdigest(),
        unique_opened_rows=opened,
        opened_writer_steps=issued,
        framed_bytes=proof_size,
        proof_file_blake3=proof_hash.hexdigest(),
    )
