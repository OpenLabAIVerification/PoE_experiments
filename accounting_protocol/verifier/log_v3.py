"""Accounting Protocol v3 — Public witness-log verification, timing bands, and B_k span (SPEC §6.1)."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import blake3

from accounting_protocol.core import crypto_v3 as c3
from .layout_v3 import SetupRecord, StepPlan, validate_reachable_progress, validate_step_plan

KIND_GENESIS = 1
KIND_ANNOUNCE = 2
KIND_COMMIT = 3
KIND_NONCE = 4
KIND_REPLY = 5


@dataclass(frozen=True)
class GenesisMsg:
    ts_ns: int
    lam0: bytes
    setup_hash: bytes


@dataclass(frozen=True)
class AnnounceMsg:
    ts_ns: int
    t: int
    s_t: bytes


@dataclass(frozen=True)
class CommitMsg:
    ts_ns: int
    t: int
    lam_t: bytes
    n_t: int
    m_t: bytes
    r_t: bytes


@dataclass(frozen=True)
class NonceMsg:
    ts_ns: int
    cid: int
    nonce: bytes


@dataclass(frozen=True)
class ReplyMsg:
    ts_ns: int
    cid: int
    T: int
    l: int
    r_done: int
    i_done: int
    response_root: bytes


LogMessage = Union[GenesisMsg, AnnounceMsg, CommitMsg, NonceMsg, ReplyMsg]


def _pack_message(msg: LogMessage) -> Tuple[int, bytes]:
    if isinstance(msg, GenesisMsg):
        assert len(msg.lam0) == 32 and len(msg.setup_hash) == 32
        return KIND_GENESIS, struct.pack("<Q", msg.ts_ns) + msg.lam0 + msg.setup_hash
    if isinstance(msg, AnnounceMsg):
        assert len(msg.s_t) == 32
        return KIND_ANNOUNCE, struct.pack("<QI", msg.ts_ns, msg.t) + msg.s_t
    if isinstance(msg, CommitMsg):
        assert len(msg.lam_t) == 32 and len(msg.m_t) == 32 and len(msg.r_t) == 32
        return KIND_COMMIT, struct.pack("<QII", msg.ts_ns, msg.t, msg.n_t) + msg.lam_t + msg.m_t + msg.r_t
    if isinstance(msg, NonceMsg):
        assert len(msg.nonce) == 32
        return KIND_NONCE, struct.pack("<QQ", msg.ts_ns, msg.cid) + msg.nonce
    if isinstance(msg, ReplyMsg):
        assert len(msg.response_root) == 32
        return (
            KIND_REPLY,
            struct.pack("<QQQiii", msg.ts_ns, msg.cid, msg.T, msg.l, msg.r_done, msg.i_done) + msg.response_root,
        )
    raise TypeError(f"unsupported log message type: {type(msg)}")


def seal_log(setup_hash: bytes, entries: Sequence[LogMessage], start_ns: int, end_ns: int) -> bytes:
    """Compute canonical BLAKE3 witness receipt over (setup_hash, start_ns, end_ns, entries)."""
    assert len(setup_hash) == 32
    cur = blake3.blake3(c3.DOM_LOG_LINE + setup_hash + struct.pack("<QQ", start_ns, end_ns)).digest()
    for seq, msg in enumerate(entries):
        kind, payload = _pack_message(msg)
        cur = blake3.blake3(c3.DOM_LOG_LINE + cur + struct.pack("<QI", seq, kind) + payload).digest()
    return cur


@dataclass(frozen=True)
class WitnessLog:
    setup: SetupRecord
    entries: Tuple[LogMessage, ...]
    start_ns: int
    end_ns: int
    receipt: bytes


@dataclass(frozen=True)
class TimingPolicy:
    """Two-band latency policy (D1 <= D2 <= hard_close) and continuous span B_k (SPEC §6.1)."""

    d1_ns: int
    d2_ns: int
    hard_close_ns: int
    max_slightly_late: int = 0
    max_very_late: int = 0
    max_crossing_replies: Optional[int] = None
    max_span_ns: Optional[int] = None
    span_k: int = 0

    def __post_init__(self) -> None:
        if not (0 < self.d1_ns <= self.d2_ns <= self.hard_close_ns):
            raise ValueError("require 0 < d1_ns <= d2_ns <= hard_close_ns")
        if self.max_slightly_late < 0 or self.max_very_late < 0 or self.span_k < 0:
            raise ValueError("negative timing count cap")
        if self.max_crossing_replies is not None and self.max_crossing_replies < 0:
            raise ValueError("negative max_crossing_replies")


@dataclass(frozen=True)
class ResolvedChallenge:
    cid: int
    nonce_ts_ns: int
    reply_ts_ns: int
    latency_ns: int
    band: str  # "on_time" | "slightly_late" | "very_late"
    nonce: bytes
    eff_nonce: bytes
    T: int
    l: int
    r_done: int
    i_done: int
    response_root: bytes
    lam_T: bytes
    lam_T1: Optional[bytes]
    s_T1: Optional[bytes]
    n_T1: Optional[int]
    crossed_commit: bool = False
    crossed_announce: bool = False


@dataclass
class PublicLogResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    commits_by_step: Dict[int, CommitMsg] = field(default_factory=dict)
    announces_by_step: Dict[int, AnnounceMsg] = field(default_factory=dict)
    lam0: bytes = c3.ZERO32
    challenges: List[ResolvedChallenge] = field(default_factory=list)
    on_time_count: int = 0
    slightly_late_count: int = 0
    very_late_count: int = 0
    crossing_commit_count: int = 0
    crossing_announce_count: int = 0
    crossing_reply_count: int = 0
    max_span_ns: int = 0
    unchallenged_bytes: int = 0


def empty_ledger_root(n_slots: int) -> bytes:
    """Empty ledger root Λ_0 (unkeyed BLAKE3 Merkle root of n_slots zero 32-byte leaves)."""
    assert n_slots > 0
    # Optimize using identical leaves at each level: O(log n_slots)!
    cur = c3.ZERO32
    n = n_slots
    # Odd-carry tree can carry a single distinct tail leaf; compute exact level-by-level with run-length pair.
    # For n_slots up to ~1M, explicit odd-carry propagation tracking (main_node, tail_node) is O(log n) exact!
    main = c3.ZERO32
    tail = c3.ZERO32
    has_distinct_tail = False
    while n > 1:
        is_root = n == 2
        if n % 2 == 0:
            new_main = c3.parent_cv_unkeyed(main, main, root=is_root)
            if has_distinct_tail:
                new_tail = c3.parent_cv_unkeyed(main, tail, root=is_root)
            else:
                new_tail = new_main
            main, tail = new_main, new_tail
            # has_distinct_tail preserved (if n==2, tail IS the root!)
        else:
            new_main = c3.parent_cv_unkeyed(main, main, root=False)
            # Odd trailing element carries up unchanged!
            new_tail = tail if has_distinct_tail else main
            main, tail = new_main, new_tail
            has_distinct_tail = True
        n = (n + 1) // 2
    return tail if has_distinct_tail else main


def compute_span_bk(intervals: Sequence[Tuple[int, int]], start_ns: int, end_ns: int, k: int) -> int:
    """Continuous span B_k = max_{0 <= i <= n-k} (r_{i+k+1} - s_i) with s_0=start_ns, r_{n+1}=end_ns."""
    n = len(intervals)
    if k >= n:
        return max(0, end_ns - start_ns)
    s = [start_ns] + [iv[0] for iv in intervals]
    r = [None] + [iv[1] for iv in intervals] + [end_ns]
    best = 0
    for i in range(0, n - k + 1):
        span = r[i + k + 1] - s[i]
        if span > best:
            best = span
    return best


def verify_public_log(
    log: WitnessLog,
    policy: TimingPolicy,
    expected_f_kv: Optional[bytes] = None,
    expected_f_pad: Optional[bytes] = None,
    step_plans: Optional[Dict[int, StepPlan]] = None,
    expected_receipt: Optional[bytes] = None,
    strict_single_socket: bool = False,
) -> PublicLogResult:
    """Verify sealed witness log in the clear (SPEC §6.1)."""
    res = PublicLogResult(ok=True)
    setup = log.setup
    setup_h = setup.setup_hash()

    def err(msg: str) -> None:
        res.ok = False
        res.errors.append(msg)

    # 1. Receipt seal & period bounds
    if log.start_ns > log.end_ns:
        err(f"invalid window bounds start_ns={log.start_ns} > end_ns={log.end_ns}")
    if expected_receipt is not None and log.receipt != expected_receipt:
        err("external witness receipt mismatch")
    if seal_log(setup_h, log.entries, log.start_ns, log.end_ns) != log.receipt:
        err("witness receipt seal mismatch")

    # 2. Account check & public filler roots
    acct_ok, unchallenged, limit = setup.check_account()
    res.unchallenged_bytes = unchallenged
    if not acct_ok:
        err(f"setup account check failed: unchallenged={unchallenged} > limit={limit}")
    if expected_f_kv is not None and expected_f_kv != setup.f_kv_root:
        err("recomputed F_kv root mismatch against setup_record")
    if expected_f_pad is not None and expected_f_pad != setup.f_pad_root:
        err("recomputed F_pad root mismatch against setup_record")

    if not log.entries:
        err("empty witness log")
        return res

    # 3. Monotonic timestamps and genesis check
    prev_ts = log.start_ns
    for idx, msg in enumerate(log.entries):
        if msg.ts_ns < prev_ts:
            err(f"non-monotonic timestamp at entry {idx}: {msg.ts_ns} < {prev_ts}")
        if msg.ts_ns > log.end_ns:
            err(f"entry {idx} timestamp {msg.ts_ns} exceeds window end_ns={log.end_ns}")
        prev_ts = msg.ts_ns

    first = log.entries[0]
    if not isinstance(first, GenesisMsg):
        err("first log entry must be GenesisMsg")
        return res

    exp_lam0 = empty_ledger_root(setup.layout.n_slots)
    if first.setup_hash != setup_h:
        err("genesis setup_hash mismatch")
    if first.lam0 != exp_lam0:
        err("genesis lam0 is not the empty all-zero ledger root")
    res.lam0 = first.lam0

    # 4. Sequential scan: commits, announces, chain R_t, single open challenge, reply-time ordering
    cur_t = 0
    cur_r = c3.chain_init(setup_h, first.lam0)
    lam_by_step: Dict[int, bytes] = {0: first.lam0}
    commit_idx_by_step: Dict[int, int] = {}
    announce_idx_by_step: Dict[int, int] = {}
    open_nonce: Optional[NonceMsg] = None
    open_nonce_idx = -1
    last_cid = -1
    pending_announce = False

    # Track pending replies (need successor closure + nonce-crossing checks after scan)
    raw_replies: List[Tuple[int, NonceMsg, int, ReplyMsg, Optional[AnnounceMsg]]] = []
    # Progress monotonicity per pending step T+1 across ALL mid-step replies in witness order
    max_prog_by_step: Dict[int, Tuple[int, int, int]] = {}

    for idx, msg in enumerate(log.entries[1:], start=1):
        if isinstance(msg, GenesisMsg):
            err(f"duplicate genesis at entry {idx}")
        elif isinstance(msg, AnnounceMsg):
            if msg.t != cur_t + 1:
                err(f"announce at entry {idx} has t={msg.t}, expected {cur_t + 1}")
            elif msg.t in res.announces_by_step:
                err(f"duplicate announce for step {msg.t}")
            else:
                res.announces_by_step[msg.t] = msg
                announce_idx_by_step[msg.t] = idx
                pending_announce = True
        elif isinstance(msg, CommitMsg):
            if msg.t != cur_t + 1:
                err(f"commit at entry {idx} has t={msg.t}, expected {cur_t + 1}")
                continue
            ann = res.announces_by_step.get(msg.t)
            if strict_single_socket and ann is None:
                err(f"commit at step {msg.t} missing preceding announcement on single ordered channel")
            s_t = ann.s_t if ann is not None else None
            exp_r = c3.chain_step(cur_r, msg.t, msg.n_t, msg.lam_t, msg.m_t, s_t=s_t)
            if msg.r_t != exp_r:
                err(f"running chain R_t mismatch at step {msg.t}")
            cur_t = msg.t
            cur_r = msg.r_t
            res.commits_by_step[msg.t] = msg
            commit_idx_by_step[msg.t] = idx
            lam_by_step[msg.t] = msg.lam_t
            pending_announce = False
        elif isinstance(msg, NonceMsg):
            if open_nonce is not None:
                err(f"overlapping challenge cid={msg.cid} while cid={open_nonce.cid} still open")
            if msg.cid <= last_cid:
                err(f"non-increasing cid={msg.cid} after {last_cid}")
            last_cid = msg.cid
            open_nonce = msg
            open_nonce_idx = idx
        elif isinstance(msg, ReplyMsg):
            if open_nonce is None:
                err(f"orphan reply cid={msg.cid} with no open challenge")
                continue
            if msg.cid != open_nonce.cid:
                err(f"reply cid={msg.cid} does not match open challenge cid={open_nonce.cid}")
                open_nonce = None
                open_nonce_idx = -1
                continue
            # Reply-time ordering
            if msg.T != cur_t:
                err(f"reply cid={msg.cid} claims T={msg.T}, but latest commit by reply time is {cur_t}")
            if strict_single_socket and (msg.l >= 0) != pending_announce:
                err(f"reply cid={msg.cid} idle/pending mismatch: l={msg.l}, pending_announce={pending_announce}")
            ann_t1: Optional[AnnounceMsg] = None
            if msg.l == c3.IDLE_LAYER_SENTINEL:
                if msg.r_done != 0 or msg.i_done != 0:
                    err(f"idle reply cid={msg.cid} has non-zero (r_done={msg.r_done}, i_done={msg.i_done})")
            else:
                if not (0 <= msg.l <= setup.layout.L):
                    err(f"reply cid={msg.cid} layer l={msg.l} out of [0, {setup.layout.L}]")
                if msg.r_done < 0 or msg.i_done < 0:
                    err(f"reply cid={msg.cid} negative progress ({msg.r_done}, {msg.i_done})")
                ann_t1 = res.announces_by_step.get(msg.T + 1)
                if ann_t1 is None:
                    err(f"mid-step reply cid={msg.cid} references unannounced step T+1={msg.T + 1}")
                # Progress monotonicity across all replies for step T+1
                prog = (msg.r_done, msg.i_done, msg.l)
                prev_prog = max_prog_by_step.get(msg.T + 1)
                if prev_prog is not None:
                    if prog[0] < prev_prog[0] or prog[1] < prev_prog[1] or prog[2] < prev_prog[2]:
                        err(
                            f"non-monotonic progress for step {msg.T + 1} at cid={msg.cid}: "
                            f"{prog} after {prev_prog}"
                        )
                max_prog_by_step[msg.T + 1] = prog
            raw_replies.append((open_nonce_idx, open_nonce, idx, msg, ann_t1))
            open_nonce = None
            open_nonce_idx = -1
        else:
            err(f"unknown message type at entry {idx}: {type(msg)}")

    if open_nonce is not None:
        err(f"unanswered open challenge cid={open_nonce.cid} at end of log")
    if strict_single_socket and pending_announce:
        err("uncommitted trailing announcement at end of log")

    # 5. Strict successor closure, timing bands, nonce-crossing band, optional phase check, and B_k span
    intervals: List[Tuple[int, int]] = []
    for n_idx, nmsg, r_idx, rmsg, ann_t1 in raw_replies:
        lat = rmsg.reply_ts_ns - nmsg.ts_ns if hasattr(rmsg, "reply_ts_ns") else rmsg.ts_ns - nmsg.ts_ns
        if lat < 0:
            err(f"negative latency at cid={rmsg.cid}")
        if lat <= policy.d1_ns:
            band = "on_time"
            res.on_time_count += 1
        elif lat <= policy.d2_ns:
            band = "slightly_late"
            res.slightly_late_count += 1
        elif lat <= policy.hard_close_ns:
            band = "very_late"
            res.very_late_count += 1
        else:
            band = "hard_miss"
            err(f"reply cid={rmsg.cid} exceeded hard_close_ns ({lat} > {policy.hard_close_ns})")

        intervals.append((nmsg.ts_ns, rmsg.ts_ns))

        lam_T = lam_by_step.get(rmsg.T, c3.ZERO32)
        lam_T1: Optional[bytes] = None
        s_T1: Optional[bytes] = None
        n_T1: Optional[int] = None

        if rmsg.l != c3.IDLE_LAYER_SENTINEL:
            c_t1 = res.commits_by_step.get(rmsg.T + 1)
            if c_t1 is None:
                err(f"strict successor closure failed: mid-step reply cid={rmsg.cid} missing commit({rmsg.T + 1})")
            else:
                lam_T1 = c_t1.lam_t
                n_T1 = c_t1.n_t
            if ann_t1 is not None:
                s_T1 = ann_t1.s_t
            # If step plans are supplied, also check reachable phase order across all replies for T+1
            if step_plans is not None and (rmsg.T + 1) in step_plans and s_T1 is not None and n_T1 is not None:
                try:
                    vp = validate_step_plan(step_plans[rmsg.T + 1], s_T1, n_T1, setup.layout.n_slots)
                    ok_p, why_p = validate_reachable_progress(
                        rmsg.l, rmsg.r_done, rmsg.i_done,
                        vp.n_reset, vp.n_import, setup.layout.L, setup.phase_order,
                    )
                    if not ok_p:
                        err(f"cid={rmsg.cid} step {rmsg.T + 1}: {why_p}")
                except ValueError as exc:
                    err(f"cid={rmsg.cid} invalid step plan {rmsg.T + 1}: {exc}")

        crossed_com = (
            rmsg.T > 0
            and rmsg.T in commit_idx_by_step
            and n_idx < commit_idx_by_step[rmsg.T] < r_idx
        )
        crossed_ann = (
            rmsg.l != c3.IDLE_LAYER_SENTINEL
            and (rmsg.T + 1) in announce_idx_by_step
            and n_idx < announce_idx_by_step[rmsg.T + 1] < r_idx
        )
        if crossed_com:
            res.crossing_commit_count += 1
        if crossed_ann:
            res.crossing_announce_count += 1
        if crossed_com or crossed_ann:
            res.crossing_reply_count += 1

        eff = c3.effective_nonce(nmsg.nonce, rmsg.T, rmsg.l, rmsg.r_done, rmsg.i_done)
        res.challenges.append(
            ResolvedChallenge(
                cid=rmsg.cid,
                nonce_ts_ns=nmsg.ts_ns,
                reply_ts_ns=rmsg.ts_ns,
                latency_ns=lat,
                band=band,
                nonce=nmsg.nonce,
                eff_nonce=eff,
                T=rmsg.T,
                l=rmsg.l,
                r_done=rmsg.r_done,
                i_done=rmsg.i_done,
                response_root=rmsg.response_root,
                lam_T=lam_T,
                lam_T1=lam_T1,
                s_T1=s_T1,
                n_T1=n_T1,
                crossed_commit=crossed_com,
                crossed_announce=crossed_ann,
            )
        )

    if res.slightly_late_count > policy.max_slightly_late:
        err(f"slightly_late_count={res.slightly_late_count} > max_slightly_late={policy.max_slightly_late}")
    if res.very_late_count > policy.max_very_late:
        err(f"very_late_count={res.very_late_count} > max_very_late={policy.max_very_late}")
    if policy.max_crossing_replies is not None and res.crossing_reply_count > policy.max_crossing_replies:
        err(f"crossing_reply_count={res.crossing_reply_count} > max_crossing_replies={policy.max_crossing_replies}")

    res.max_span_ns = compute_span_bk(intervals, log.start_ns, log.end_ns, policy.span_k)
    if policy.max_span_ns is not None and res.max_span_ns > policy.max_span_ns:
        err(f"continuous span B_{policy.span_k}={res.max_span_ns} > max_span_ns={policy.max_span_ns}")

    return res
