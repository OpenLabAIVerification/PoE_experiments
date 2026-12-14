"""Fresh-process check of a synthetic audit. The original timing is a claim."""

import hmac

from blake3 import blake3

from .ledger import challenge, start, step_root
from .transcript import Transcript


class Chain:
    """Reconstruct placement and validate an externally anchored commitment."""

    def __init__(self, manifest):
        self.transcript = Transcript(manifest["header"], manifest["requests"])
        self.root = start(manifest)
        self.samples = 0

    def append(self, event, proof):
        self.transcript.apply(event, proof["accepted"])
        update = bytes.fromhex(proof["digest"])
        self.root = step_root(self.root, event, proof["accepted"], update)
        if self.root.hex() != proof["root"]:
            raise ValueError(f"chain mismatch at {event['step']}")
        n = len(self.transcript.replay.active)
        count = proof["count"]
        if type(count) is not int or count != min(16, n):
            raise ValueError("unexpected challenge width")
        self.samples += count
        return challenge(self.root, bytes.fromhex(proof["nonce"]), n, count)

    def finish(self, anchor):
        self.transcript.finish()
        if not hmac.compare_digest(self.root.hex(), anchor):
            raise ValueError("wrong terminal anchor")


class Recheck:
    """Reproduce each forward from synthetic prompts. No saved KV is used."""

    def __init__(self, oracle, manifest, events, proofs, anchor):
        if len(events) != len(proofs):
            raise ValueError("chain length")
        if manifest["header"] != oracle.header:
            raise ValueError("incompatible geometry")
        self.chain = Chain(manifest)
        self.oracle, self.events, self.proofs = oracle, events, proofs
        self.padding = oracle.padding
        self.i = 0
        self.anchor = anchor

    def after_forward(self, event, slots):
        self.oracle.after_forward(event, slots)

    def settle(self, event, accepted):
        import torch

        from .oracle import raw

        if self.i >= len(self.events):
            raise ValueError("extra model step")
        target = self.events[self.i]
        proof = self.proofs[self.i]
        if dict(event, us=target["us"]) != target or accepted != proof["accepted"]:
            raise ValueError(f"non-reproducible schedule or output at {self.i + 1}")
        key, chosen = self.chain.append(target, proof)
        self.oracle.settle(event, accepted)
        if self.oracle.proofs[-1]["digest"] != proof["digest"]:
            raise ValueError(f"non-reproducible KV at {self.i + 1}")
        expected = self.oracle.old_expected
        cpu = blake3(raw(expected[torch.tensor(chosen, device=expected.device)]), key=key)
        if cpu.hexdigest() != proof["reply"]:
            raise ValueError(f"incorrect readback at {self.i + 1}")
        self.i += 1

    def finish(self):
        if self.i != len(self.events):
            raise ValueError("missing model steps")
        self.chain.finish(self.anchor)

    def result(self):
        return dict(
            events=self.i,
            checked_slots=self.chain.samples,
            anchor=self.anchor,
            cpu_readback_match=True,
            update_match=True,
            outputs_match=True,
        )


def verify_online(manifest, lines, anchor):
    """Metadata-only check. Requires an external anchor to detect rewriting."""
    import json

    from .ledger import derive

    tr = Transcript(manifest["header"], manifest["requests"])
    root = start(manifest)
    empty = blake3(key=derive("update", root)).hexdigest()
    mode = manifest["mode"]
    if mode not in ("write", "meta", "seal"):
        raise ValueError("unsupported commitment")
    writes = hashed = 0
    size = tr.replay.block_size
    for line in lines:
        event, accepted, digest = json.loads(line)
        tr.apply(event, accepted)
        n = sum(row[2] for row in event["write"])
        writes += n
        k = n if mode == "write" else 0
        if mode == "seal":
            k = size * sum(
                (pos + length) // size - pos // size for _, pos, length in event["write"]
            )
        if (k == 0) != (digest == empty):
            raise ValueError("missing or unexpected content")
        hashed += k
        root = step_root(root, event, accepted, bytes.fromhex(digest))
    tr.finish()
    if not hmac.compare_digest(anchor, root.hex()):
        raise ValueError("anchor mismatch")
    return dict(events=tr.replay.step, updates=writes, hashed=hashed, root=root.hex())
