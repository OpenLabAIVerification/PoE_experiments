"""A local witness makes fresh random decisions when it receives roots.

The Unix socketpair deliberately excludes external networking. This witness is
a timing and protocol prototype. It shares the machine's trust domain.
"""

import json
import math
import secrets
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

from .ledger import Selector, bulk_key
from .probes import check_blind, reply_key, versioned

FRAME = struct.Struct("<Q32s")
ARRIVAL = struct.Struct("<Q")


def _due(elapsed_ns, mean_ms):
    """Probability of at least one Poisson arrival in the elapsed interval."""
    # Quantize to a 64-bit draw. Keep a positive probability on clock ties.
    chance = -math.expm1(-max(1, elapsed_ns) / (mean_ms * 1_000_000))
    return secrets.randbits(64) < math.ceil(chance * (1 << 64))


def choose_probe(elapsed_ns, interval_ms, bulk_interval_ms, every_bulk=False):
    """Condition only on the last inter-root time. No cooldown on either stream."""
    if any(type(x) is not int or x < 0 for x in (interval_ms, bulk_interval_ms)):
        raise ValueError("invalid probe intervals")
    if elapsed_ns is not None and (type(elapsed_ns) is not int or elapsed_ns < 0):
        raise ValueError("nonmonotone witness clock")
    if every_bulk:
        return "bulk"
    if elapsed_ns is None:
        return "sample"  # Bootstrap, as in the original protocol.
    # A full scan substitutes for any sparse probe at the same boundary.
    if bulk_interval_ms and _due(elapsed_ns, bulk_interval_ms):
        return "bulk"
    if not interval_ms or _due(elapsed_ns, interval_ms):
        return "sample"
    return None


def recv_exact(sock, size):
    parts = bytearray()
    while len(parts) < size:
        part = sock.recv(size - len(parts))
        if not part:
            raise ConnectionError("witness channel closed")
        parts.extend(part)
    return bytes(parts)


def check_arrivals(path, probe, receipts):
    """Validate the new witness clock alongside the original fixed root frames."""
    if not versioned(probe):
        return
    directory = Path(path)
    roots, rem = divmod((directory / "roots.bin").stat().st_size, FRAME.size)
    data = (directory / "arrivals.bin").read_bytes()
    if not roots or rem or len(data) != roots * ARRIVAL.size:
        raise ValueError("incomplete witness arrival log")
    ticks = [ns for (ns,) in ARRIVAL.iter_unpack(data)]
    if ticks[0] or any(t < s for s, t in zip(ticks, ticks[1:], strict=False)):
        raise ValueError("invalid witness arrival order")
    every = probe.get("every_bulk", False)
    if (
        not receipts
        or receipts[0]["step"] != 1
        or ((every or not probe["interval_ms"]) and len(receipts) != roots)
    ):
        raise ValueError("mandatory challenge missing")
    last = 0
    nonces = set()
    for q in receipts:
        step, issued = q["step"], q["issued_ns"]
        if type(step) is not int or not last < step <= roots or type(issued) is not int:
            raise ValueError("invalid witness sequence")
        nonce = bytes.fromhex(q["nonce"])
        if len(nonce) != 32 or nonce in nonces or len(bytes.fromhex(q["reply"])) != 32:
            raise ValueError("invalid or repeated challenge nonce or malformed reply")
        nonces.add(nonce)
        kind = q["kind"]
        if (
            kind not in ("sample", "bulk")
            or (every and kind != "bulk")
            or (not every and kind == "bulk" and (step == 1 or not probe.get("bulk_interval_ms")))
        ):
            raise ValueError("unexpected challenge kind")
        elapsed = q["roundtrip_us"]
        if (
            type(elapsed) not in (int, float)
            or not math.isfinite(elapsed)
            or elapsed <= 0
            or type(q["issued_us"]) is not int
            or issued // 1000 != q["issued_us"]
            or issued < ticks[step - 1]
            or (step < roots and issued + round(elapsed * 1000) > ticks[step])
        ):
            raise ValueError("inconsistent witness times")
        last = step
    return ticks


def worker(fd, out, width, interval_ms, capacity, bulk_interval_ms, every_bulk=False):
    n = 0
    last = None
    before = previous = None
    with (
        socket.socket(fileno=fd) as peer,
        (out / "roots.bin").open("wb") as roots,
        (out / "arrivals.bin").open("wb") as arrivals,
        (out / "probes.jsonl").open("w") as log,
    ):
        peer.sendall(b"R")
        while True:
            frame = recv_exact(peer, FRAME.size)
            step, root = FRAME.unpack(frame)
            if step == 0:
                if n == 0 or root != last:
                    raise ValueError("unmatched final anchor")
                return
            n += 1
            if step != n:
                raise ValueError("nonconsecutive root")
            last = root
            now = time.monotonic_ns()
            if before is None:
                before = now
            roots.write(frame)
            arrivals.write(ARRIVAL.pack(now - before))
            kind = choose_probe(
                None if previous is None else now - previous,
                interval_ms,
                bulk_interval_ms,
                every_bulk,
            )
            previous = now
            if kind is None:
                peer.sendall(b".")
                continue
            bulk = kind == "bulk"
            nonce = secrets.token_bytes(32)
            start = time.monotonic_ns()
            peer.sendall((b"!" if bulk else b"?") + nonce)
            reply = recv_exact(peer, 32)
            end = time.monotonic_ns()
            item = dict(
                step=n,
                root=root.hex(),
                nonce=nonce.hex(),
                count=capacity if bulk else width,
                kind=kind,
                reply=reply.hex(),
                issued_ns=start - before,
                issued_us=(start - before) // 1000,
                roundtrip_us=(end - start) / 1000,
            )
            log.write(json.dumps(item, separators=(",", ":")) + "\n")


class Witness:
    def __init__(
        self,
        layers,
        directory,
        width=16,
        interval_ms=200,
        bulk_interval_ms=0,
        sweep=False,
        every_bulk=False,
        whole_block=False,
        *,
        protocol,
        reply_commitment,
        blind,
    ):
        import torch

        from .kvhash import KVHasher

        check_blind(dict(protocol=protocol, reply_commitment=reply_commitment), blind)
        self.blind = blind
        self.capacity = layers[0].shape[0] * 16
        if not 0 < width <= self.capacity or min(interval_ms, bulk_interval_ms) < 0:
            raise ValueError("invalid probe dimensions")
        self.width = width
        if every_bulk and whole_block:
            raise ValueError("full scans at every step omit sparse probes")
        self.selector = Selector(self.capacity, width, sweep, whole_block, mixed=sweep)
        self.hasher = KVHasher(layers, bytes(32), self.capacity)
        self.full = (
            torch.arange(self.capacity, device="cuda", dtype=torch.long)
            if bulk_interval_ms or every_bulk
            else None
        )
        self.staging = torch.empty(32 + 8 * width, dtype=torch.uint8, pin_memory=True)
        self.key = self.staging[:32].numpy()
        self.slots = self.staging[32:].view(torch.long).numpy()
        self.dev = self.staging.to("cuda")
        self.status = torch.zeros((), dtype=torch.int32, device="cuda")
        self.published = 0
        self.count = 0
        self.out = Path(directory)
        self.out.mkdir(parents=True, exist_ok=True)
        self.sock, child = socket.socketpair()
        self.sock.settimeout(30)
        with child:
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "kvproof.witness",
                    str(child.fileno()),
                    str(self.out.resolve()),
                    str(width),
                    str(interval_ms),
                    str(self.capacity),
                    str(bulk_interval_ms),
                    str(int(every_bulk)),
                ],
                pass_fds=(child.fileno(),),
            )
        if recv_exact(self.sock, 1) != b"R":
            raise RuntimeError("no response from local witness")

    def publish(self, step, root):
        import torch

        if step != self.published + 1:
            raise ValueError("root out of order")
        self.sock.sendall(FRAME.pack(step, root))
        self.published = step
        action = recv_exact(self.sock, 1)
        if action == b".":
            return
        if action not in (b"?", b"!"):
            raise ValueError("bad witness message")
        nonce = bytes(recv_exact(self.sock, 32))
        if action == b"!":
            if self.full is None:
                raise ValueError("unexpected bulk probe")
            key = bulk_key(root, nonce, self.capacity)
            slots = self.full
        else:
            key, chosen = self.selector.draw(root, nonce)
            self.slots[:] = chosen
            slots = self.dev[32:].view(torch.long)
        self.key[:] = memoryview(reply_key(key, self.blind))
        self.dev.copy_(self.staging, non_blocking=True)
        response = self.hasher.digest(slots, status=self.status, device_key=self.dev[:32])
        self.sock.sendall(response.cpu().numpy().tobytes())
        self.count += 1
        # The untrusted serving-side worker can materialize historical
        # proofs only for sparse selections. The verifier derives its own.
        return chosen if action == b"?" else None

    def close(self, anchor):
        try:
            self.sock.sendall(FRAME.pack(0, anchor))
        finally:
            self.sock.close()
        if self.proc.wait(timeout=10) or self.status.item():
            raise ValueError("witness or response error")

    def abort(self):
        self.sock.close()
        self.proc.wait(timeout=10)


if __name__ == "__main__":
    worker(
        int(sys.argv[1]),
        Path(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
        int(sys.argv[6]),
        bool(int(sys.argv[7])),
    )
