"""Accounting Protocol v3 — Stateless online witness process & sealed BLAKE3 log reader (SPEC §4.3 & §5.1).

Wire framing (1-byte tag + fixed little-endian binary payload, zero JSON on wire, no variant selector):
  prover -> witness:
    b'G' + 64 B: lam0(32B) || setup_hash(32B)
    b'S' + 36 B: t(u32) || s_t(32B)
    b'C' + 104 B: t(u32) || lam_t(32B) || n_t(u32) || m_t(32B) || r_t(32B)
    b'R' + 56 B: cid(u32) || T(u64) || l(i32) || r_done(i32) || i_done(i32) || response_root(32B)
    b'X' + 0 B: close & seal session log
  witness -> prover:
    b'N' + 36 B: cid(u32) || nonce(32B)
"""
from __future__ import annotations

import json
import os
import queue
import secrets
import select
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from accounting_v3.verifier import layout_v3 as lay3
from accounting_v3.verifier import log_v3 as log3

NS = 10**9
NEVER = 10**18
CLOSE = b"X"

# Exact SPEC §4.3 wire structs
F_GENESIS = struct.Struct("<32s32s")           # 64 B
F_ANNOUNCE = struct.Struct("<I32s")            # 36 B
F_COMMIT = struct.Struct("<I32sI32s32s")       # 104 B
F_NONCE = struct.Struct("<I32s")               # 36 B
F_REPLY = struct.Struct("<IQiii32s")           # 56 B

INBOUND_FRAMES = {
    b"G": F_GENESIS,
    b"S": F_ANNOUNCE,
    b"C": F_COMMIT,
    b"R": F_REPLY,
}

# Binary sealed log format:
#   Header: MAGIC (8B) || setup_hash (32B) || start_ns (u64)
#   Records: kind (u8) || payload_len (u32) || payload (exact log_v3._pack_message bytes)
#   Trailer: kind=0xFF (u8) || end_ns (u64) || count (u64) || receipt (32B)
LOG_MAGIC = b"POEV3LOG"
TRAILER_KIND = 0xFF
HDR_LOG = struct.Struct("<8s32sQ")
REC_HDR = struct.Struct("<BI")
TRAILER_FMT = struct.Struct("<BQQ32s")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("truncated V3 witness stream")
        buf += chunk
    return bytes(buf)


def worker(
    sock: socket.socket,
    path: str | Path,
    *,
    rate_hz: float = 1.0,
    reply_timeout_ns: Optional[int] = None,
    gaps_ns: Optional[Sequence[int]] = None,
    start_delay_ns: int = 0,
) -> int:
    """Stateless V3 witness event loop (separate process, no GPU, framing checks only)."""
    rng = secrets.SystemRandom()
    delays = iter(gaps_ns) if gaps_ns is not None else None

    def next_gap() -> int:
        if delays is not None:
            return next(delays, NEVER)
        return max(1, round(rng.expovariate(rate_hz) * NS))

    start_ns = time.monotonic_ns()
    entries: List[log3.LogMessage] = []
    setup_hash: Optional[bytes] = None
    open_cid: Optional[int] = None
    open_deadline: Optional[int] = None
    next_cid = 1
    status = 0

    with open(path, "xb") as f:
        def append_msg(msg: log3.LogMessage) -> None:
            kind, payload = log3._pack_message(msg)
            f.write(REC_HDR.pack(kind, len(payload)))
            f.write(payload)
            entries.append(msg)

        # Wait for genesis first (bounded framing check)
        try:
            k = sock.recv(1)
            if k != b"G":
                raise ValueError(f"expected genesis frame b'G', got {k!r}")
            raw_g = _recv_exact(sock, F_GENESIS.size)
            ts = max(start_ns, time.monotonic_ns())
            lam0, setup_hash = F_GENESIS.unpack(raw_g)
            f.write(HDR_LOG.pack(LOG_MAGIC, setup_hash, start_ns))
            append_msg(log3.GenesisMsg(ts, lam0, setup_hash))
        except Exception:
            return 2

        next_at = time.monotonic_ns() + (start_delay_ns if start_delay_ns > 0 else next_gap())
        due_count = 0

        try:
            while True:
                now = time.monotonic_ns()
                if open_cid is not None and open_deadline is not None and now > open_deadline:
                    # Hard reply timeout reached -> fail open challenge and stop issuing?
                    # Keep stateless: record nothing bogus; leave open challenge unanswered so verifier rejects.
                    open_deadline = None

                while next_at <= now:
                    due_count += 1
                    next_at += next_gap()

                if open_cid is None and due_count > 0:
                    due_count -= 1
                    cid = next_cid
                    next_cid += 1
                    nonce = secrets.token_bytes(32)
                    issue_ts = max(entries[-1].ts_ns, time.monotonic_ns())
                    append_msg(log3.NonceMsg(issue_ts, cid, nonce))
                    sock.sendall(b"N" + F_NONCE.pack(cid, nonce))
                    open_cid = cid
                    open_deadline = (issue_ts + reply_timeout_ns) if reply_timeout_ns is not None else None
                    continue

                wake = next_at if open_deadline is None else min(next_at, open_deadline + 1)
                wait_s = max(0.0, min(0.05, (wake - now) / NS))
                if not select.select([sock], [], [], wait_s)[0]:
                    continue

                k = sock.recv(1)
                if k in (b"", CLOSE):
                    break
                fmt = INBOUND_FRAMES.get(k)
                if fmt is None:
                    raise ValueError(f"unknown inbound frame {k!r}")
                raw = _recv_exact(sock, fmt.size)
                ts = max(entries[-1].ts_ns, time.monotonic_ns())
                if k == b"G":
                    raise ValueError("duplicate genesis")
                elif k == b"S":
                    t, s_t = F_ANNOUNCE.unpack(raw)
                    append_msg(log3.AnnounceMsg(ts, t, s_t))
                elif k == b"C":
                    t, lam_t, n_t, m_t, r_t = F_COMMIT.unpack(raw)
                    append_msg(log3.CommitMsg(ts, t, lam_t, n_t, m_t, r_t))
                elif k == b"R":
                    cid, T, l_v, r_done, i_done, resp = F_REPLY.unpack(raw)
                    append_msg(log3.ReplyMsg(ts, cid, T, l_v, r_done, i_done, resp))
                    if open_cid == cid:
                        open_cid = None
                        open_deadline = None
        except (ValueError, ConnectionError, OSError):
            status = 2

        end_ns = max(entries[-1].ts_ns if entries else start_ns, time.monotonic_ns())
        receipt = log3.seal_log(setup_hash, entries, start_ns, end_ns)
        f.write(TRAILER_FMT.pack(TRAILER_KIND, end_ns, len(entries), receipt))
        f.flush()
    return status


def read_witness_log(path: str | Path, setup: lay3.SetupRecord) -> log3.WitnessLog:
    """Parse a sealed binary V3 witness log file directly into verifier.log_v3.WitnessLog."""
    data = Path(path).read_bytes()
    if len(data) < HDR_LOG.size + TRAILER_FMT.size:
        raise ValueError("truncated V3 witness log")
    magic, setup_hash, start_ns = HDR_LOG.unpack_from(data, 0)
    if magic != LOG_MAGIC:
        raise ValueError(f"bad witness log magic {magic!r}")
    if setup_hash != setup.setup_hash():
        raise ValueError("witness log header setup_hash mismatch")

    off = HDR_LOG.size
    entries: List[log3.LogMessage] = []
    end_ns = 0
    receipt = b""
    trailer_seen = False

    while off < len(data):
        kind = data[off]
        if kind == TRAILER_KIND:
            if off + TRAILER_FMT.size != len(data):
                raise ValueError("trailing bytes after witness trailer")
            _, end_ns, count, receipt = TRAILER_FMT.unpack_from(data, off)
            if count != len(entries):
                raise ValueError(f"trailer entry count {count} != {len(entries)}")
            trailer_seen = True
            break
        _, plen = REC_HDR.unpack_from(data, off)
        off += REC_HDR.size
        payload = data[off:off + plen]
        if len(payload) != plen:
            raise ValueError("truncated log record")
        off += plen
        if kind == log3.KIND_GENESIS:
            ts, = struct.unpack_from("<Q", payload, 0)
            entries.append(log3.GenesisMsg(ts, payload[8:40], payload[40:72]))
        elif kind == log3.KIND_ANNOUNCE:
            ts, t = struct.unpack_from("<QI", payload, 0)
            entries.append(log3.AnnounceMsg(ts, t, payload[12:44]))
        elif kind == log3.KIND_COMMIT:
            ts, t, n_t = struct.unpack_from("<QII", payload, 0)
            entries.append(log3.CommitMsg(ts, t, payload[16:48], n_t, payload[48:80], payload[80:112]))
        elif kind == log3.KIND_NONCE:
            ts, cid = struct.unpack_from("<QQ", payload, 0)
            entries.append(log3.NonceMsg(ts, cid, payload[16:48]))
        elif kind == log3.KIND_REPLY:
            ts, cid, T, l_v, r_done, i_done = struct.unpack_from("<QQQiii", payload, 0)
            entries.append(log3.ReplyMsg(ts, cid, T, l_v, r_done, i_done, payload[36:68]))
        else:
            raise ValueError(f"unknown log record kind {kind}")

    if not trailer_seen:
        raise ValueError("missing witness log trailer")
    return log3.WitnessLog(setup=setup, entries=tuple(entries), start_ns=start_ns, end_ns=end_ns, receipt=receipt)


class WitnessLinkV3:
    """Prover-side handle spawning an isolated stateless V3 witness process over a Unix socketpair."""

    def __init__(
        self,
        log_path: str | Path,
        lam0: bytes,
        setup_hash: bytes,
        *,
        rate_hz: float = 1.0,
        reply_timeout_ns: Optional[int] = None,
        gaps_ns: Optional[Sequence[int]] = None,
        start_delay_ns: int = 0,
        reader: bool = False,
    ):
        assert len(lam0) == 32 and len(setup_hash) == 32
        self.log_path = Path(log_path)
        self.socket, child = socket.socketpair()
        cfg = dict(
            rate_hz=rate_hz,
            reply_timeout_ns=reply_timeout_ns,
            gaps_ns=list(gaps_ns) if gaps_ns is not None else None,
            start_delay_ns=start_delay_ns,
        )
        repo_root = str(Path(__file__).resolve().parent.parent.parent)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": repo_root}
        self.child = subprocess.Popen(
            [sys.executable, "-m", "accounting_v3.witness.witness_v3", str(child.fileno()), str(self.log_path), json.dumps(cfg)],
            pass_fds=(child.fileno(),),
            env=env,
        )
        child.close()
        self.nonces: queue.Queue[Tuple[int, bytes]] = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True) if reader else None
        if self._reader is not None:
            self._reader.start()
        self.socket.sendall(b"G" + F_GENESIS.pack(lam0, setup_hash))

    def _read_loop(self) -> None:
        try:
            while True:
                k = self.socket.recv(1)
                if not k:
                    return
                if k != b"N":
                    raise ConnectionError(f"unexpected witness frame {k!r}")
                cid, nonce = F_NONCE.unpack(_recv_exact(self.socket, F_NONCE.size))
                self.nonces.put((cid, nonce))
        except (ConnectionError, OSError):
            return

    def announce(self, t: int, s_t: bytes) -> None:
        assert len(s_t) == 32
        self.socket.sendall(b"S" + F_ANNOUNCE.pack(t, s_t))

    def commit(self, t: int, lam_t: bytes, n_t: int, m_t: bytes, r_t: bytes) -> None:
        assert len(lam_t) == 32 and len(m_t) == 32 and len(r_t) == 32
        self.socket.sendall(b"C" + F_COMMIT.pack(t, lam_t, n_t, m_t, r_t))

    def reply(self, cid: int, T: int, l_v: int, r_done: int, i_done: int, response_root: bytes) -> None:
        assert len(response_root) == 32
        self.socket.sendall(b"R" + F_REPLY.pack(cid, T, l_v, r_done, i_done, response_root))

    def close(self, timeout: float = 15.0) -> None:
        try:
            self.socket.sendall(CLOSE)
        except OSError:
            pass
        code = self.child.wait(timeout=timeout)
        if self._reader is not None:
            self._reader.join(timeout)
        self.socket.close()
        if code != 0:
            raise RuntimeError(f"V3 witness process exited with status {code}")


if __name__ == "__main__":
    cfg = json.loads(sys.argv[3])
    with socket.socket(fileno=int(sys.argv[1])) as ch:
        sys.exit(worker(ch, sys.argv[2], **cfg))
