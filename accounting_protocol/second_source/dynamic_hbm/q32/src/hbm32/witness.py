"""One local witness. A root is the first eligible cut after a scheduled arrival."""

import hashlib
import json
import os
import secrets
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

FRAME = struct.Struct("<Q32s32sB")
INDEXED_FRAME = struct.Struct("<Q32s32sB32s")
INDEX_MODE = "destinations"
MODULUS = 21888242871839275222246405745257275088548364400416034343698204186575808495617
NAMES = ("bulk", "scatter", "chunk_c2")
ZERO = bytes(32)


def recv(sock, n):
    data = bytearray()
    while len(data) < n:
        part = sock.recv(n - len(data))
        if not part:
            raise ConnectionError("truncated witness exchange")
        data += part
    return bytes(data)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def worker(fd, path, mode, forced, send_draw=False):
    rng = secrets.SystemRandom()
    if mode not in ("random", "fixed", "quiet", INDEX_MODE):
        raise ValueError(mode)
    fixed = {int(k): v for k, v in forced.items()}
    start = None

    def elapsed():
        return time.monotonic_ns() - start

    # Draw independently of the submitted roots. A busy service may have
    # multiple outstanding arrivals. The lag is part of the observed cost.
    def delay():
        return max(1, round(1e9 * rng.expovariate(1.0)))

    total = 0
    step = 0
    next_at = delay()
    seal = hashlib.sha256()
    with socket.socket(fileno=fd) as sock, path.open("xb") as f:

        def log(row):
            payload = encoded(row)
            seal.update(payload)
            f.write(payload)

        sock.settimeout(120)
        log(dict(type="plan", mode=mode, forced=forced))
        sock.sendall(b"R")
        while True:
            frame = INDEXED_FRAME if mode == INDEX_MODE else FRAME
            i, root, boundary, last, *index = frame.unpack(recv(sock, frame.size))
            if index and (
                int.from_bytes(index[0], "little") >= MODULUS or (not i and index[0] != ZERO)
            ):
                raise ValueError("invalid index field")
            if i != step or last not in (0, 1) or (last and boundary == ZERO):
                raise ValueError("unexpected step or missing terminal state")
            if start is None:
                start = time.monotonic_ns()
            now = elapsed()
            if not step:
                first_time = now
            log(
                dict(
                    type="cut",
                    i=i,
                    root=root.hex(),
                    end=boundary.hex() if boundary != ZERO else "",
                    received_ns=now,
                    last=bool(last),
                    **({"destinations": index[0].hex()} if index else {}),
                )
            )
            due = []
            if step in fixed:
                due.append((now, fixed.pop(step), "fixed"))
            if mode in ("random", INDEX_MODE):
                while next_at <= now:
                    k = rng.randrange(30)
                    label = "bulk" if k == 0 else ("scatter" if k <= 10 else "chunk_c2")
                    due.append((next_at, label, "random"))
                    next_at += delay()
            for scheduled, label, law in due:
                code = NAMES.index(label)
                nonce = secrets.token_bytes(32)
                query = dict(
                    type="query",
                    i=i,
                    id=total,
                    scheduled_ns=scheduled,
                    label=label,
                    nonce=nonce.hex(),
                    law=law,
                )
                log(query)
                f.flush()
                issued = elapsed()
                sock.sendall(bytes([code + 1]) + nonce)
                answer = recv(sock, 32)
                done = elapsed()
                # Random audit selection comes after the digest. The public
                # fixture is a trusted witness transcript, not a signature.
                draw = secrets.token_hex(32)
                log(
                    dict(
                        type="reply",
                        i=i,
                        id=total,
                        issued_ns=issued,
                        done_ns=done,
                        digest=answer.hex(),
                        draw=draw,
                    )
                )
                if send_draw:
                    # The time is fixed before disclosing the sample. In
                    # particular this is a response to an actual digest.
                    sock.sendall(struct.pack("<Q32s", scheduled - first_time, bytes.fromhex(draw)))
                total += 1
            if last:
                if fixed:
                    raise ValueError("missing mandatory observation")
                f.write(encoded(dict(type="close", steps=i, count=total, sha256=seal.hexdigest())))
                f.flush()
                sock.sendall(b"F")
                return
            sock.sendall(b".")
            step += 1


class Endpoint:
    def __init__(self, path, mode, forced, observe=None):
        self.observe = observe
        self.indexed = mode == INDEX_MODE
        if self.indexed and not callable(getattr(observe, "step_digest", None)):
            raise ValueError("missing destination index source")
        self.socket, child = socket.socketpair()
        self.socket.settimeout(120)
        self.child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "hbm32.witness",
                str(child.fileno()),
                str(path),
                mode,
                json.dumps(forced),
                str(int(observe is not None)),
            ],
            pass_fds=(child.fileno(),),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        child.close()
        if recv(self.socket, 1) != b"R":
            raise RuntimeError("no witness")
        self.sent = 0
        self.closed = False

    def send(self, i, root, boundary, respond, last=False):
        if self.closed or i != self.sent:
            raise ValueError("out-of-order publication")
        if self.indexed:
            dest = self.observe.step_digest(i)
            if type(dest) is not bytes or len(dest) != 32:
                raise ValueError("wrong index digest length")
            packet = INDEXED_FRAME.pack(i, root, boundary, last, dest)
        else:
            packet = FRAME.pack(i, root, boundary, last)
        self.socket.sendall(packet)
        while True:
            cmd = recv(self.socket, 1)
            if cmd in (b".", b"F"):
                if (cmd == b"F") != last:
                    raise RuntimeError("receipt mismatch")
                break
            if not 1 <= cmd[0] <= len(NAMES):
                raise RuntimeError("invalid command")
            label = NAMES[cmd[0] - 1]
            nonce = recv(self.socket, 32)
            digest = respond(i, root, label, nonce)
            if len(digest) != 32:
                raise ValueError("reply length")
            self.socket.sendall(digest)
            if self.observe is not None:
                scheduled, draw = struct.unpack("<Q32s", recv(self.socket, 40))
                self.observe(i, root, label, nonce, digest, scheduled, draw)
        self.sent += 1
        self.closed = bool(last)

    def close(self):
        self.socket.close()
        if self.child.wait(timeout=15) != 0 or not self.closed:
            raise RuntimeError("incomplete witness session")


FIELDS = {
    "plan": {"type", "mode", "forced"},
    "cut": {"type", "i", "last", "received_ns", "root", "end"},
    "query": {"type", "i", "id", "scheduled_ns", "law", "label", "nonce"},
    "reply": {"type", "i", "id", "issued_ns", "done_ns", "digest", "draw"},
    "close": {"type", "steps", "count", "sha256"},
}
COUNTS = {"i", "id", "issued_ns", "done_ns", "steps", "count", "received_ns", "scheduled_ns"}


class Record:
    def __init__(self, path):
        self.cuts = []
        self.receipts = {}
        self.path = Path(path)
        self.count = 0
        pending = None
        seal = hashlib.sha256()
        seen = set()
        draws = set()
        i = -1
        stamp = -1
        last = False
        last_arrival = -1
        closed = False
        fields = FIELDS
        with self.path.open("rb") as f:
            for lineno, line in enumerate(f):
                item = json.loads(line)
                if (
                    not isinstance(item, dict)
                    or fields.get(item.get("type")) != item.keys()
                    or line != encoded(item)
                    or closed
                    or any(type(item[k]) is not int or item[k] < 0 for k in COUNTS & item.keys())
                ):
                    raise ValueError("noncanonical or trailing data")
                if lineno == 0:
                    if item["type"] != "plan" or item["mode"] not in (
                        "random",
                        "quiet",
                        "fixed",
                        INDEX_MODE,
                    ):
                        raise ValueError("missing witness plan")
                    self.mode = item["mode"]
                    if self.mode == INDEX_MODE:
                        fields = FIELDS | {"cut": FIELDS["cut"] | {"destinations"}}
                    forced = {int(k): v for k, v in item["forced"].items()}
                    if (
                        any(k < 0 or v not in NAMES for k, v in forced.items())
                        or {str(k): v for k, v in forced.items()} != item["forced"]
                    ):
                        raise ValueError("invalid fixed schedule")
                    self.forced = dict(forced)
                elif pending is not None:
                    if (
                        item["type"] != "reply"
                        or item["i"] != i
                        or item["id"] != self.count
                        or not stamp <= item["issued_ns"] < item["done_ns"]
                        or len(bytes.fromhex(item["digest"])) != 32
                        or len(bytes.fromhex(item["draw"])) != 32
                        or bytes.fromhex(item["draw"]) in draws
                    ):
                        raise ValueError("missing or inconsistent reply")
                    draws.add(bytes.fromhex(item["draw"]))
                    stamp = item["done_ns"]
                    self.receipts.setdefault(i, []).append(pending | item)
                    self.count += 1
                    pending = None
                elif item["type"] == "cut":
                    if self.mode == INDEX_MODE:
                        x = bytes.fromhex(item["destinations"])
                        if (
                            len(x) != 32
                            or x.hex() != item["destinations"]
                            or int.from_bytes(x, "little") >= MODULUS
                            or (not item["i"] and x != ZERO)
                        ):
                            raise ValueError("noncanonical index")
                    if (
                        last
                        or type(item["last"]) is not bool
                        or item["i"] != len(self.cuts)
                        or item["received_ns"] < stamp
                        or len(bytes.fromhex(item["root"])) != 32
                        or (item["end"] and len(bytes.fromhex(item["end"])) != 32)
                    ):
                        raise ValueError("inconsistent root")
                    i = item["i"]
                    stamp = item["received_ns"]
                    self.cuts.append(item)
                    last = item["last"]
                    if (last or i == 0) and not item["end"]:
                        raise ValueError("missing boundary")
                elif item["type"] == "query":
                    if (
                        i < 0
                        or item["i"] != i
                        or item["id"] != self.count
                        or bytes.fromhex(item["nonce"]) in seen
                        or len(bytes.fromhex(item["nonce"])) != 32
                        or item["label"] not in NAMES
                    ):
                        raise ValueError("wrong challenge")
                    seen.add(bytes.fromhex(item["nonce"]))
                    target = item["scheduled_ns"]
                    cut = self.cuts[i]["received_ns"]
                    if item["law"] == "fixed":
                        if forced.pop(i, None) != item["label"] or target != cut:
                            raise ValueError("incorrect fixed probe")
                    elif (
                        item["law"] != "random"
                        or self.mode not in ("random", INDEX_MODE)
                        or not i
                        or not max(last_arrival, self.cuts[i - 1]["received_ns"]) < target <= cut
                    ):
                        raise ValueError("not first eligible cut")
                    else:
                        last_arrival = target
                    pending = item
                elif item["type"] == "close":
                    if (
                        not last
                        or item["steps"] != i
                        or item["count"] != self.count
                        or forced
                        or item["sha256"] != seal.hexdigest()
                    ):
                        raise ValueError("invalid closing receipt")
                    closed = True
                    self.digest = item["sha256"]
                else:
                    raise ValueError("unknown record")
                seal.update(line)
        if not closed:
            raise ValueError("truncated witness record")

    def check(self, i, root, boundary):
        row = self.cuts[i]
        if row["root"] != root.hex() or row["end"] != (boundary.hex() if boundary != ZERO else ""):
            raise ValueError(f"unwitnessed checkpoint {i}")


if __name__ == "__main__":
    worker(
        int(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        json.loads(sys.argv[4]),
        len(sys.argv) > 5 and sys.argv[5] == "1",
    )
