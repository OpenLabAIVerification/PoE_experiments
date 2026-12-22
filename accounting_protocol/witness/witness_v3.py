"""Accounting Protocol v3 — Stateless online witness process & sealed BLAKE3 log reader (SPEC §4.3 & §5.1).

Wire framing (1-byte tag + fixed little-endian binary payload, zero JSON on wire, no variant selector):
  prover -> witness:
    b'S' + 36 B: t(u32) || s_t(32B)
    b'C' + 104 B: t(u32) || lam_t(32B) || n_t(u32) || m_t(32B) || r_t(32B)
    b'R' + 56 B: cid(u32) || T(u64) || l(i32) || r_done(i32) || i_done(i32) || response_root(32B)
    b'E' + 0 B: ordered end-of-observation marker (sent under responder mutex; drains any racing reply)
  witness -> prover:
    b'N' + 36 B: cid(u32) || nonce(32B)

Control channel (ctl socketpair, setup/lifecycle only):
  prover -> witness: lam0(32B) || setup_hash(32B)
  witness -> prover: b'Y' (ready barrier)
  prover -> witness: b'G' (open observation window [start_ns, end_ns] & log genesis)
  witness -> prover: receipt(32B) (after ordered b'E' + drain + seal + witness.receipt write)
"""
from __future__ import annotations

import gc
import json
import math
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

import blake3

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3

NS = 10**9
NEVER = 10**18
END_OBS = b"E"
DEFAULT_REPLY_TIMEOUT_NS = 30 * NS

# Exact SPEC §4.3 wire structs
F_GENESIS = struct.Struct("<32s32s")           # 64 B (over ctl handshake)
F_ANNOUNCE = struct.Struct("<I32s")            # 36 B
F_COMMIT = struct.Struct("<I32sI32s32s")       # 104 B
F_NONCE = struct.Struct("<I32s")               # 36 B
F_REPLY = struct.Struct("<IQiii32s")           # 56 B

INBOUND_FRAMES = {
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
    ctl: socket.socket,
    path: str | Path,
    *,
    rate_hz: float = 1.0,
    reply_timeout_ns: Optional[int] = DEFAULT_REPLY_TIMEOUT_NS,
    gaps_ns: Optional[Sequence[int]] = None,
    start_delay_ns: int = 0,
) -> int:
    """Stateless V3 witness event loop (separate process, no GPU, framing & timeout checks only).

    Round 08 lifecycle & timing semantics:
      - Readiness handshake over ctl: recv(lam0 || setup_hash) -> send(b'Y') -> recv(b'G').
      - Skip-while-busy Poisson opportunities (memorylessly draws a fresh Exp(rate_hz) wait after each reply;
        no backlog queueing) with explicit [start_ns, end_ns] bounds for B_k.
      - Absolute pending-reply expiry (cannot be starved by incoming S/C frames).
      - Ordered b'E' end-of-observation marker stops new nonces and drains any racing in-flight reply before sealing.
    """
    if gaps_ns is None and (not math.isfinite(rate_hz) or rate_hz <= 0):
        return 2
    rng = secrets.SystemRandom()
    delays = iter(gaps_ns) if gaps_ns is not None else None

    def next_gap() -> int:
        if delays is not None:
            return next(delays, NEVER)
        return max(1, round(rng.expovariate(rate_hz) * NS))

    # Readiness barrier before opening timed observation window
    try:
        lam0, setup_hash = F_GENESIS.unpack(_recv_exact(ctl, F_GENESIS.size))
        ctl.sendall(b"Y")
        go = _recv_exact(ctl, 1)
        if go != b"G":
            raise ValueError(f"expected go byte b'G', got {go!r}")
    except Exception:
        return 2

    start_ns = time.monotonic_ns()
    last_ts_ns = start_ns
    entry_count = 0
    open_cid: Optional[int] = None
    open_deadline: Optional[int] = None
    next_cid = 1
    stop = False
    status = 0
    buf = bytearray()

    log_path = Path(path)
    gc_was_enabled = gc.isenabled()
    with log_path.open("x+b") as f:
        def append_raw(kind: int, ts_ns: int, payload: bytes) -> None:
            nonlocal last_ts_ns, entry_count
            f.write(REC_HDR.pack(kind, len(payload)))
            f.write(payload)
            last_ts_ns = ts_ns
            entry_count += 1

        f.write(HDR_LOG.pack(LOG_MAGIC, setup_hash, start_ns))
        append_raw(log3.KIND_GENESIS, start_ns, struct.pack("<Q", start_ns) + lam0 + setup_hash)

        next_at = start_ns + (start_delay_ns if start_delay_ns > 0 else next_gap())

        # Suspend cyclic GC during timed observation & drain; restore unconditionally on exit.
        # Combined with O(1) streaming storage (no retained entries list), this eliminates witness GC pauses.
        gc.disable()
        try:
            while not stop or open_cid is not None:
                now = time.monotonic_ns()

                # Enforce absolute pending-reply timeout (never starved by S/C traffic)
                if open_cid is not None and open_deadline is not None and now >= open_deadline:
                    status = 3
                    break

                # Issue at most one open nonce when due (skip opportunities while busy; no backlog)
                if not stop and open_cid is None and now >= next_at:
                    cid = next_cid
                    next_cid += 1
                    nonce = secrets.token_bytes(32)
                    issue_ts = max(last_ts_ns, time.monotonic_ns())
                    append_raw(log3.KIND_NONCE, issue_ts, struct.pack("<QQ", issue_ts, cid) + nonce)
                    sock.sendall(b"N" + F_NONCE.pack(cid, nonce))
                    open_cid = cid
                    open_deadline = (issue_ts + reply_timeout_ns) if reply_timeout_ns is not None else None
                    continue

                if open_cid is not None:
                    wake = open_deadline if open_deadline is not None else (now + NS)
                elif stop:
                    wake = now + NS
                else:
                    wake = next_at
                wait_s = max(0.0, min(0.05, (wake - now) / NS))
                ready = select.select([sock, ctl], [], [], wait_s)[0]
                if ctl in ready:
                    raise ConnectionError("aborted by worker over control channel")
                if sock not in ready:
                    continue

                chunk = sock.recv(65536)
                recv_ts = max(last_ts_ns, time.monotonic_ns())
                if open_cid is not None and open_deadline is not None and recv_ts >= open_deadline:
                    status = 3
                    break
                if not chunk:
                    if not stop or open_cid is not None:
                        raise EOFError("worker disconnected before ordered end/drain")
                    break
                buf.extend(chunk)

                timed_out = False
                while buf:
                    tag = bytes(buf[:1])
                    if tag == END_OBS:
                        if stop:
                            raise ValueError("duplicate end-of-observation marker")
                        stop = True
                        del buf[0]
                        continue
                    fmt = INBOUND_FRAMES.get(tag)
                    if fmt is None:
                        raise ValueError(f"unknown inbound frame {tag!r}")
                    if len(buf) < 1 + fmt.size:
                        break
                    raw = bytes(buf[1:1 + fmt.size])
                    del buf[:1 + fmt.size]
                    if tag == b"S":
                        if stop:
                            raise ValueError("late announce frame after end marker")
                        t, s_t = fmt.unpack(raw)
                        append_raw(log3.KIND_ANNOUNCE, recv_ts, struct.pack("<QI", recv_ts, t) + s_t)
                    elif tag == b"C":
                        if stop:
                            raise ValueError("late commit frame after end marker")
                        t, lam_t, n_t, m_t, r_t = fmt.unpack(raw)
                        append_raw(log3.KIND_COMMIT, recv_ts, struct.pack("<QII", recv_ts, t, n_t) + lam_t + m_t + r_t)
                    elif tag == b"R":
                        cid, T, l_v, r_done, i_done, resp = fmt.unpack(raw)
                        if open_cid is None or cid != open_cid:
                            raise ValueError(f"unexpected reply cid={cid} (open={open_cid})")
                        if open_deadline is not None and recv_ts >= open_deadline:
                            status = 3
                            timed_out = True
                            break
                        append_raw(
                            log3.KIND_REPLY,
                            recv_ts,
                            struct.pack("<QQQiii", recv_ts, cid, T, l_v, r_done, i_done) + resp,
                        )
                        open_cid = None
                        open_deadline = None
                        # Memoryless skip-while-busy: draw fresh exponential wait after reply
                        next_at = recv_ts + next_gap()
                if timed_out:
                    break
            if status == 0 and buf:
                raise ValueError("truncated trailing witness frame")
        except (ValueError, ConnectionError, EOFError, OSError):
            status = 2
        finally:
            if gc_was_enabled:
                gc.enable()

        end_ns = max(last_ts_ns, time.monotonic_ns())
        # Stream-seal exact canonical receipt directly from written log (O(1) RAM; identical to log3.seal_log)
        f.flush()
        f.seek(HDR_LOG.size)
        cur = blake3.blake3(c3.DOM_LOG_LINE + setup_hash + struct.pack("<QQ", start_ns, end_ns)).digest()
        for seq in range(entry_count):
            hdr = f.read(REC_HDR.size)
            if len(hdr) != REC_HDR.size:
                raise RuntimeError("witness log truncated during streaming seal")
            kind, plen = REC_HDR.unpack(hdr)
            payload = f.read(plen)
            if len(payload) != plen:
                raise RuntimeError("witness log payload truncated during streaming seal")
            cur = blake3.blake3(c3.DOM_LOG_LINE + cur + struct.pack("<QI", seq, kind) + payload).digest()
        receipt = cur
        f.seek(0, os.SEEK_END)
        f.write(TRAILER_FMT.pack(TRAILER_KIND, end_ns, entry_count, receipt))
        f.flush()

    if status == 0:
        receipt_path = log_path.parent / "witness.receipt"
        receipt_path.write_bytes(receipt)
        try:
            ctl.sendall(receipt)
            # Keep socket open while worker joins its native responder
            ctl.recv(1)
        except OSError:
            pass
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
    """Prover-side handle spawning an isolated stateless V3 witness process over Unix socketpairs."""

    def __init__(
        self,
        log_path: str | Path,
        lam0: bytes,
        setup_hash: bytes,
        *,
        rate_hz: float = 1.0,
        reply_timeout_ns: Optional[int] = DEFAULT_REPLY_TIMEOUT_NS,
        gaps_ns: Optional[Sequence[int]] = None,
        start_delay_ns: int = 0,
        reader: bool = False,
    ):
        assert len(lam0) == 32 and len(setup_hash) == 32
        self.log_path = Path(log_path)
        self.socket, child = socket.socketpair()
        self.ctl, ctl_child = socket.socketpair()
        self.ctl.settimeout(45.0)
        cfg = dict(
            rate_hz=rate_hz,
            reply_timeout_ns=reply_timeout_ns,
            gaps_ns=list(gaps_ns) if gaps_ns is not None else None,
            start_delay_ns=start_delay_ns,
        )
        repo_root = str(Path(__file__).resolve().parent.parent.parent)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": repo_root}
        fds = (child.fileno(), ctl_child.fileno())
        self.child = subprocess.Popen(
            [
                sys.executable, "-m", "accounting_protocol.witness.witness_v3",
                str(fds[0]), str(fds[1]), str(self.log_path), json.dumps(cfg),
            ],
            pass_fds=fds,
            env=env,
        )
        child.close()
        ctl_child.close()
        self.ctl.sendall(F_GENESIS.pack(lam0, setup_hash))
        if _recv_exact(self.ctl, 1) != b"Y":
            raise RuntimeError("V3 witness readiness handshake failed")
        self._started = False
        self._finished = False
        self.receipt: Optional[bytes] = None
        self.nonces: queue.Queue[Tuple[int, bytes]] = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True) if reader else None
        if self._reader is not None:
            self._reader.start()
            self.go()

    def go(self) -> None:
        """Open the timed observation window after the responder/reader is attached."""
        if not self._started:
            self.ctl.sendall(b"G")
            self._started = True

    def start(self, responder) -> None:
        """Attach native responder and open the timed observation window."""
        responder.start(self.socket.fileno())
        self.go()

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

    def finish(self, responder=None) -> bytes:
        """Send ordered b'E' (via responder mutex if native), drain racing reply, and receive 32 B receipt."""
        if self._finished:
            assert self.receipt is not None
            return self.receipt
        if responder is not None:
            responder.finish()
        else:
            self.socket.sendall(END_OBS)
        receipt = _recv_exact(self.ctl, 32)
        if responder is not None:
            responder.check()
        self.receipt = receipt
        self._finished = True
        return receipt

    def close(self, timeout: float = 15.0) -> None:
        try:
            if not self._finished and self._started:
                try:
                    self.socket.sendall(END_OBS)
                    self.receipt = _recv_exact(self.ctl, 32)
                    self._finished = True
                except OSError:
                    pass
        finally:
            try:
                self.socket.close()
            except OSError:
                pass
            try:
                self.ctl.close()
            except OSError:
                pass
        code = self.child.wait(timeout=timeout)
        if self._reader is not None:
            self._reader.join(timeout)
        if code != 0:
            raise RuntimeError(f"V3 witness process exited with status {code}")


if __name__ == "__main__":
    cfg = json.loads(sys.argv[4])
    with socket.socket(fileno=int(sys.argv[1])) as ch, socket.socket(fileno=int(sys.argv[2])) as ctl_s:
        sys.exit(worker(ch, ctl_s, sys.argv[3], **cfg))
