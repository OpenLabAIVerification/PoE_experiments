"""Independent witness and sealed transcript for layer-boundary probes. CPU only."""

import hashlib
import json
import secrets
import select
import socket
import struct
import sys
import time
from pathlib import Path

try:
    from kvproof.ledger import derive
except ModuleNotFoundError as error:
    if error.name != "blake3":
        raise
    from .portable import derive

CUT = struct.Struct("<cI32s32s")
BEGIN = struct.Struct("<cI32s")
PARK = struct.Struct("<cI")
ANSWER = struct.Struct("<c32sQQ")
LABELS = ("bulk", "scatter", "chunk_c2")
SPACING = 4
NS = 10**9
ZERO = bytes(32)
LAW = dict(
    version="q32/live-layers/1",
    layers=64,
    spacing=SPACING,
    mean_delay_ns=NS,
    mix=dict(bulk=1, scatter=10, chunk_c2=19),
    gate_before_nonce=True,
)


def token(i, k):
    if not 0 < i < 1 << 25 or not 0 <= k <= 64 or k % SPACING:
        raise ValueError("invalid pause position")
    return (i << 7) + k


def context(root, announcement, i, k):
    return derive("q32/live-layers/1", root, announcement, struct.pack("<I", token(i, k)))


def encoded(row):
    return json.dumps(row, separators=(",", ":"), sort_keys=True).encode("ascii") + b"\n"


def _frame(sock, msg):
    if sock.send(msg) != len(msg):
        raise ConnectionError("short packet from witness")


def worker(sock, path, *, gaps=None):
    """The test hook supplies a finite schedule, never used by the CLI."""
    rng = secrets.SystemRandom()
    delays = iter(gaps) if gaps is not None else None

    def gap():
        return (
            next(delays, 10**16) if delays is not None else max(1, round(rng.expovariate(1) * NS))
        )

    origin = None
    end = None
    pending = None
    root = begin = None
    step = -1
    count = 0
    last_gate = (0, 0)
    ready = False
    next_at = gap()
    seal = hashlib.sha256()
    sock.settimeout(120)
    with path.open("xb") as f:

        def log(**row):
            msg = encoded(row)
            seal.update(msg)
            f.write(msg)

        log(type="plan", law=LAW, test=delays is not None)
        _frame(sock, b"O")
        while True:
            if pending is None and ready and origin is not None:
                if end is not None and next_at > end:
                    break
                now = time.monotonic_ns() - origin
                if now >= next_at:
                    pending = "pause"
                    _frame(sock, b"P")
                    log(type="pause", id=count, scheduled_ns=next_at, requested_ns=now)
                    next_at += gap()
                elif not select.select([sock], [], [], (next_at - now) / NS)[0]:
                    continue
            data = sock.recv(256)
            stamp = time.monotonic_ns()
            if data == b"Y":
                if ready:
                    raise ValueError("two responders")
                ready = True
                continue
            kind = data[:1]
            if origin is None:
                if kind != b"I":
                    raise ValueError("no initial root")
                origin = stamp
            now = stamp - origin
            if kind in (b"I", b"C", b"F"):
                _, i, settled, boundary = CUT.unpack(data)
                last = kind == b"F"
                if (
                    end is not None
                    or pending == "challenge"
                    or i != step + 1
                    or (kind == b"I") != (step == -1)
                    or (kind == b"C") != (begin is not None)
                    or (boundary != ZERO) != (last or i % 128 == 0)
                ):
                    raise ValueError("step order or unannounced forward")
                step = i
                root = boundary if boundary != ZERO else settled
                begin = None
                if last:
                    end = now
                log(
                    type="cut",
                    i=i,
                    last=last,
                    received_ns=now,
                    root=settled.hex(),
                    end=boundary.hex() if boundary != ZERO else "",
                )
            elif kind == b"B":
                _, i, digest = BEGIN.unpack(data)
                if (
                    end is not None
                    or pending == "challenge"
                    or begin is not None
                    or i != step + 1
                    or digest == ZERO
                ):
                    raise ValueError("incorrect announcement")
                begin = digest
                log(type="begin", i=i, received_ns=now, schedule=begin.hex())
            elif kind == b"G":
                _, value = PARK.unpack(data)
                i, k = divmod(value, 128)
                if (
                    pending != "pause"
                    or not ready
                    or (end is None and (i != step + 1 or begin is None))
                    or (i, k) <= last_gate
                    or (end is not None and (i != step or k))
                ):
                    raise ValueError("gate outside announced step")
                target = context(root, begin or ZERO, i, k)
                if end is None:
                    last_gate = i, k
                # The position is fixed before sampling either recipe or nonce.
                draw = rng.randrange(30)
                code = 0 if draw == 0 else (1 if draw <= 10 else 2)
                nonce = secrets.token_bytes(32)
                issued = time.monotonic_ns() - origin
                _frame(sock, b"N" + bytes([code]) + target + nonce)
                log(
                    type="challenge",
                    id=count,
                    i=i,
                    k=k,
                    parked_ns=now,
                    issued_ns=issued,
                    target=target.hex(),
                    nonce=nonce.hex(),
                    label=LABELS[code],
                )
                pending = "challenge"
            elif kind == b"R":
                if pending != "challenge":
                    raise ValueError("unsolicited answer")
                _, result, main, total = ANSWER.unpack(data)
                log(
                    type="reply",
                    id=count,
                    done_ns=now,
                    digest=result.hex(),
                    main_ns=main,
                    gpu_ns=total,
                )
                count += 1
                pending = None
            else:
                raise ValueError("unexpected packet or disconnection")
        f.write(encoded(dict(type="close", count=count, steps=step, sha256=seal.hexdigest())))
    _frame(sock, b"D")


def value(x):
    b = bytes.fromhex(x)
    if len(b) != 32 or b.hex() != x:
        raise ValueError("expected canonical digest")
    return b


class LayerLog:
    """Check time order and the full public state machine, including the final drain."""

    def __init__(self, path, *, testing=False):
        self.path = Path(path)
        self.cuts, self.begins, self.queries = [], {}, []
        self.receipts = {}
        self.digest = None
        self.count = 0
        seal = hashlib.sha256()
        root = begin = pause = challenge = None
        closed = False
        previous = -1
        scheduled = 0
        used = set()
        last_position = (0, 0)
        with self.path.open("rb") as f:
            for index, line in enumerate(f):
                item = json.loads(line)
                tag = item.get("type")
                if self.digest is not None or encoded(item) != line:
                    raise ValueError("trailing or noncanonical row")
                for name, x in item.items():
                    if name in {"i", "id", "k", "steps", "count"} or name.endswith("_ns"):
                        if type(x) is not int or x < 0:
                            raise ValueError("invalid event number")
                if index == 0:
                    if encoded(dict(type="plan", law=LAW, test=testing)) != line:
                        raise ValueError("unsupported experiment")
                elif tag == "close":
                    if (
                        item
                        != dict(
                            type="close",
                            count=self.count,
                            steps=len(self.cuts) - 1,
                            sha256=seal.hexdigest(),
                        )
                        or not closed
                        or pause
                        or challenge
                        or begin
                    ):
                        raise ValueError("wrong close or outstanding work")
                    self.digest = seal.hexdigest()
                    continue
                elif tag == "cut":
                    i = item["i"]
                    last = item["last"]
                    at = item["received_ns"]
                    if (
                        set(item) != {"type", "i", "received_ns", "last", "root", "end"}
                        or closed
                        or challenge
                        or type(last) is not bool
                        or i != len(self.cuts)
                        or (not i and (at or last))
                        or bool(begin) != bool(i and not last)
                        or bool(item["end"]) != (last or i % 128 == 0)
                    ):
                        raise ValueError("invalid cut")
                    settled = value(item["root"])
                    if item["end"] and value(item["end"]) == ZERO:
                        raise ValueError("zero boundary")
                    root = value(item["end"]) if item["end"] else settled
                    self.cuts.append(item)
                    begin = None
                    closed = last
                elif tag == "begin":
                    at = item["received_ns"]
                    if (
                        set(item) != {"type", "i", "received_ns", "schedule"}
                        or closed
                        or challenge
                        or begin is not None
                        or root is None
                        or item["i"] != len(self.cuts)
                    ):
                        raise ValueError("invalid slot commitment")
                    begin = value(item["schedule"])
                    if begin == ZERO:
                        raise ValueError("missing slot commitment")
                    self.begins[item["i"]] = item
                elif tag == "pause":
                    at = item["requested_ns"]
                    if (
                        set(item) != {"type", "id", "scheduled_ns", "requested_ns"}
                        or pause
                        or challenge
                        or root is None
                        or item["id"] != self.count
                        or not scheduled < item["scheduled_ns"] <= at
                    ):
                        raise ValueError("invalid or duplicate pause")
                    pause = item
                    scheduled = item["scheduled_ns"]
                elif tag == "challenge":
                    at = item["issued_ns"]
                    i, k = item["i"], item["k"]
                    if (
                        set(item)
                        != {
                            "type",
                            "id",
                            "i",
                            "k",
                            "parked_ns",
                            "issued_ns",
                            "target",
                            "nonce",
                            "label",
                        }
                        or not pause
                        or challenge
                        or item["id"] != self.count
                        or item["label"] not in LABELS
                        or value(item["nonce"]) in used
                        or (closed and (i != len(self.cuts) - 1 or k))
                        or (not closed and (i != len(self.cuts) or not begin))
                        or (i, k) <= last_position
                        or not previous <= item["parked_ns"] <= at
                        or value(item["target"]) != context(root, begin or ZERO, i, k)
                    ):
                        raise ValueError("challenge does not bind this gate")
                    if not closed:
                        last_position = (i, k)
                    used.add(value(item["nonce"]))
                    challenge = item
                elif tag == "reply":
                    at = item["done_ns"]
                    if (
                        set(item) != {"type", "id", "done_ns", "digest", "main_ns", "gpu_ns"}
                        or not challenge
                        or item["id"] != self.count
                        or not 0 < item["main_ns"] <= item["gpu_ns"]
                        or at <= challenge["issued_ns"]
                    ):
                        raise ValueError("invalid receipt")
                    value(item["digest"])
                    entry = {**pause, **challenge, **item}
                    del entry["type"]
                    self.queries.append(entry)
                    self.receipts.setdefault(entry["i"], []).append(entry)
                    self.count += 1
                    pause = challenge = None
                else:
                    raise ValueError("unrecognized event")
                if index:
                    if at < previous:
                        raise ValueError("out-of-order event")
                    previous = at
                seal.update(line)
        if self.digest is None or not self.cuts or scheduled > self.cuts[-1]["received_ns"]:
            raise ValueError("unclosed timeline or arrival after service")

    def check(self, i, settled, boundary):
        c = self.cuts[i]
        if c["root"] != settled.hex() or c["end"] != (boundary.hex() if boundary != ZERO else ""):
            raise ValueError(f"unmatched step {i}")


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        worker(channel, Path(sys.argv[2]))
