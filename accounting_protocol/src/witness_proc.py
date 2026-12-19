"""The witness as a separate process (SPEC 6.1, 6.2; amendment 2 of section 13): a Poisson schedule from the operating
system's random source, the witness core of witness.py (framing checks only; the log of SPEC 6.5, so the log is the
same in both modes) and a sealed log file. The prover's end is Link: R_0, S_{t,j}, R_t and replies go one way and never
wait; nonces and draws arrive on a reader thread. No acknowledgements, no pause handshake: the timed exchange is the
nonce and the reply (R6). In deployment the witness runs on the verifier's side; here the prover's end starts it.

    link = Link(path, R0, layout=C_L, m=128, kind="lane128")   # starts the process
    link.schedule(t, j, S); link.commit(t, R)            # one-way
    cid, nonce, kind = link.nonces.get()                 # (or on_nonce=callback)
    link.reply(cid, T, gate, response); nonce2 = link.draw(cid, timeout)   # T, gate: the prover's own state
    link.close()                                         # the witness seals its file: witness_log.read(path)

Parts:
  recv     reads one framed message
  worker   the witness process: a select() loop with gaps from secrets.SystemRandom().expovariate (gaps= fixes them
           for tests); each message handled by witness.Witness (with the arrival queue and the reply timeout) and
           logged as a witness.encoded line; the file opened in "xb" mode (never overwritten) and sealed with SHA-256
           in a close line
  Link     the prover's end: a socketpair whose other end is passed to the child process (CUDA hidden from it),
           one-way sends, and a reader thread for nonces and draws
The strict reader of the sealed file is witness_log.read.
"""
import hashlib
import json
import os
import queue
import secrets
import select
import socket
import subprocess
import sys
import threading

import witness as W

NS = 10 ** 9
NEVER = 10 ** 18
CLOSE = b"X"                                    # prover -> witness: end of the session (the witness seals its file)


def recv(sock, n):
    data = bytearray()
    while len(data) < n:
        part = sock.recv(n - len(data))
        if not part:
            raise ConnectionError("truncated witness exchange")
        data += part
    return bytes(data)


def worker(sock, path, *, m=128, kind="lane128", rate_hz=1.0, reply_timeout_ns=None, gaps=None, secret=None):
    """Serve one prover on sock until it closes, logging to path (created, never overwritten). Challenge arrivals:
    exponential gaps of mean 1/rate_hz from the OS (or gaps: a finite list in ns, a test hook, logged as test), counted
    from the witness's start, whatever it receives (R7); an arrival while a challenge is open waits until it closes.
    Returns 0, or 2 after a framing error (the log is sealed either way)."""
    rng = secrets.SystemRandom()
    delays = iter(gaps) if gaps is not None else None

    def gap():
        return next(delays, NEVER) if delays is not None else max(1, round(rng.expovariate(rate_hz) * NS))

    seal, count, status = hashlib.sha256(), 0, 0
    with open(path, "xb") as f:

        def sink(entry):
            nonlocal count
            line = W.encoded(entry)
            seal.update(line)
            f.write(line)
            count += 1

        w = W.Witness(secret or secrets.token_bytes(32), None, m, kind, rate_hz=rate_hz,
                      reply_timeout_ns=reply_timeout_ns, test=gaps is not None, sink=sink, send=sock.sendall)
        next_at, due = gap(), []
        try:
            while True:
                now = w.now()
                w.expire(now)
                while next_at <= now:
                    due.append(next_at)
                    next_at += gap()
                if w.open is None and due:
                    w.issue(due.pop(0))
                    continue
                wake = next_at if w.deadline() is None else min(next_at, w.deadline() + 1)
                if not select.select([sock], [], [], max(0, wake - now) / NS)[0]:
                    continue
                k = sock.recv(1)
                if k in (b"", CLOSE):
                    break
                if k not in W.FRAMES:
                    raise W.ProtocolError(f"unknown message type {k!r}")
                frame = k + recv(sock, W.FRAMES[k].size)
                w.receive(frame, now=w.now())
        except (W.ProtocolError, ConnectionError):
            status = 2
        f.write(W.encoded(dict(type="close", entries=count, sha256=seal.hexdigest())))
    return status


class Link:
    """The prover's end of the witness. schedule and commit have the names prover.Image calls on its link."""

    def __init__(self, path, genesis, *, layout, m=128, kind="lane128", rate_hz=1.0, reply_timeout_ns=None, gaps=None,
                 secret=None, on_nonce=None, on_draw=None, reader=True):
        """Starts the witness process (logging to path) and sends R_0 and the layout commitment C_L (layout, SPEC 4).
        gaps, secret: test hooks (a deterministic
        schedule; a known witness key, to compare with an in-process witness). on_nonce(cid, nonce, kind),
        on_draw(cid, nonce2): called on the reader thread; without them, nonces and draws go to the queues.
        reader=False: no reader thread; another reader (the live demo's native responder) owns socket.fileno() for
        everything after R_0 until close."""
        self.socket, child = socket.socketpair()
        cfg = dict(m=m, kind=kind, rate_hz=rate_hz, reply_timeout_ns=reply_timeout_ns, gaps=gaps,
                   secret=secret.hex() if secret else None)
        self.child = subprocess.Popen([sys.executable, os.path.abspath(__file__), str(child.fileno()), str(path),
                                       json.dumps(cfg)], pass_fds=(child.fileno(),),
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        child.close()
        self.kind, self.received = kind, 0
        self.nonces, self.draws = queue.Queue(), queue.Queue()
        self.on_nonce, self.on_draw = on_nonce, on_draw
        self.reader = threading.Thread(target=self._read, daemon=True) if reader else None
        if self.reader is not None:
            self.reader.start()
        assert len(genesis) == 32 and len(layout) == 32
        self._send(b"G" + W.FRAMES[b"G"].pack(genesis, layout))

    def _send(self, frame):
        self.socket.sendall(frame)                  # one-way: nothing waits for the witness

    def schedule(self, t: int, j: int, S: bytes):
        assert len(S) == 32
        self._send(b"S" + W.FRAMES[b"S"].pack(t, j, S))

    def commit(self, t: int, R: bytes):
        assert len(R) == 32
        self._send(b"C" + W.FRAMES[b"C"].pack(t, R))

    def reply(self, cid: int, t: int, gate, response: bytes):
        """The reply for the prover's state when it sends it (t: the commits sent; gate None: no step announced since);
        the draw arrives later (draw, draws or on_draw)."""
        self._send(b"R" + W.FRAMES[b"R"].pack(cid, W.reply_bytes(t, gate, self.kind, response)))

    def draw(self, cid: int, timeout=None):
        """nonce2 of challenge cid, or None if it does not come within timeout seconds (draw_timeout_ns)."""
        while True:
            try:
                c, nonce2 = self.draws.get(timeout=timeout)
            except queue.Empty:
                return None
            if c == cid:
                return nonce2

    def _read(self):
        try:
            while True:
                k = recv(self.socket, 1)
                st = {b"N": W.NONCE, b"D": W.DRAW}.get(k)
                if st is None:
                    raise ConnectionError(f"unknown message from the witness {k!r}")
                f = st.unpack(recv(self.socket, st.size))
                self.received += 1 + st.size
                if k == b"N":
                    item = (f[0], f[1], f[2].rstrip(b"\0").decode())
                    self.on_nonce(*item) if self.on_nonce else self.nonces.put(item)
                else:
                    self.on_draw(*f) if self.on_draw else self.draws.put(f)
        except (ConnectionError, OSError):
            return

    def close(self, timeout=15):
        """End the session: the witness writes its close line (the receipt) and exits."""
        self.socket.sendall(CLOSE)
        code = self.child.wait(timeout=timeout)
        if self.reader is not None:
            self.reader.join(timeout)
        self.socket.close()
        if code != 0:
            raise RuntimeError(f"witness process exited with status {code}")


if __name__ == "__main__":
    cfg = json.loads(sys.argv[3])
    cfg["secret"] = bytes.fromhex(cfg["secret"]) if cfg.get("secret") else None
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        sys.exit(worker(channel, sys.argv[2], **cfg))
