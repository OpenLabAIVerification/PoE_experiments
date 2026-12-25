"""Accounting Protocol v3 — Standalone vLLM placement observer & local post-release reset schedule.

Round 08 updates:
  - Full 64-bit private req_id (row_req_ids: uint64) separate from engine-local index q.
  - Real per-row producer coordinates (prod_sid, prod_steps, prod_slots) for multi-step split prompts
    and physical block-allocated slots (no scalar step=1 or slot=pos assumptions).
  - Strict generated-token feedback enforcement (fail closed on mismatch; supports both same-session
    and cross-session producer->consumer handoff feedback).
  - No artificial request-lifetime protocol abort (max_request_steps is optional harness guard only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.kernels import schedule_v3 as s3

AGES = {"prefill": 0, "decode": 256}  # Local post-release reset grace period (engine policy, NOT on wire)

_EMPTY_I32 = np.empty(0, dtype=np.int32)
_EMPTY_I32.flags.writeable = False
_EMPTY_I32_3 = np.empty((0, 3), dtype=np.int32)
_EMPTY_I32_3.flags.writeable = False
_EMPTY_U8_32 = np.empty((0, 32), dtype=np.uint8)
_EMPTY_U8_32.flags.writeable = False


class PlacementV3:
    """Observes synchronous V1 vLLM scheduler deltas & row order (standalone zero-V2 replacement for vllm_obs)."""

    def __init__(self, block_size: int = s3.BS, fill: bool = True):
        self.block_size = block_size
        self.fill = fill
        self.ids: Dict[str, int] = {}
        self.lengths: Dict[str, int] = {}
        self.steps = 0

    def begin(self, so) -> Tuple[List[int], List[List[int]], dict]:
        if (
            so.new_block_ids_to_zero
            or so.scheduled_spec_decode_tokens
            or so.kv_cache_block_copies
            or (so.kv_connector_metadata and not self.fill)
            or so.scheduled_encoder_inputs
        ):
            raise ValueError("unsupported implicit KV write, connector, encoder, or speculation")
        release: List[int] = []
        bind: List[List[int]] = []
        code = lambda rid: self.ids.get(rid, -1)  # noqa: E731
        preempt = so.preempted_req_ids or set()
        obs: dict = dict(
            finished=sorted(code(r) for r in so.finished_req_ids),
            preempted=sorted(code(r) for r in preempt),
            hit=[],
            fill=[],
        )
        fills = {}
        if self.fill:
            m = so.kv_connector_metadata
            if type(m).__name__ != "DecodeBenchConnectorMetadata":
                raise ValueError(f"unsupported connector metadata {type(m)}")
            fills = dict(m.reqs_to_fill)
            if set(fills) - {r.req_id for r in so.scheduled_new_reqs}:
                raise ValueError("KV fill for a request that is not new in this step")
        for rid in so.finished_req_ids | preempt:
            if rid in self.lengths:
                release.append(self.ids[rid])
                del self.lengths[rid]
        release.sort()
        for req in so.scheduled_new_reqs:
            if req.req_id in self.lengths:
                raise ValueError("new request already mapped")
            n0 = len(bind)
            self._append(req.req_id, req.block_ids, bind)
            local = int(req.num_computed_tokens)
            if req.req_id in fills:
                (ids,), ext = fills.pop(req.req_id)
                local -= ext
                bs = self.block_size
                if (
                    ext <= 0
                    or local < 0
                    or local % bs
                    or list(ids) != list(req.block_ids[0][local // bs:-(-(local + ext) // bs)])
                ):
                    raise ValueError("injected blocks differ from request blocks")
                obs["fill"].append([code(req.req_id), local, int(ext)])
            obs["hit"] += [int(j < local // self.block_size) for j in range(len(bind) - n0)]
        cached = so.scheduled_cached_reqs
        for rid, blocks, c in zip(cached.req_ids, cached.new_block_ids, cached.num_computed_tokens, strict=True):
            resumed = rid in cached.resumed_req_ids
            if resumed and rid in self.lengths:
                raise ValueError("resume without release")
            if not resumed and rid not in self.lengths:
                raise ValueError("unknown cached request")
            n0 = len(bind)
            if blocks is not None:
                self._append(rid, blocks, bind)
            obs["hit"] += [int(resumed and j < c // self.block_size) for j in range(len(bind) - n0)]
        if fills:
            raise ValueError("unconsumed KV fills")
        return release, bind, obs

    def _append(self, rid: str, groups, bind: List[List[int]]) -> None:
        (physical,) = groups
        offset = self.lengths.get(rid, 0)
        ident = self.ids[rid]
        for j, p in enumerate(physical, offset):
            bind.append([ident, j, int(p)])
        self.lengths[rid] = offset + len(physical)

    def end(self, so, batch, delta: Tuple[List[int], List[List[int]], dict]) -> dict:
        release, bind, obs = delta
        positions = batch.num_computed_tokens_cpu
        counts = so.num_scheduled_tokens
        write = (
            [[self.ids[r], int(positions[i]), counts[r]] for i, r in enumerate(batch.req_ids)]
            if counts
            else []
        )
        if sum(w[2] for w in write) != so.total_num_scheduled_tokens:
            raise ValueError("incomplete worker row order")
        self.steps += 1
        return dict(step=self.steps, release=release, bind=bind, write=write, obs=obs)


@dataclass
class StepV3:
    t: int
    release: np.ndarray          # int32 released local_q indices
    bind: np.ndarray             # int32 [k, 3]: (local_q, logical_block, phys_block)
    inject: np.ndarray           # int32 [k, 3]: (local_q, pos, count)
    rs: np.ndarray               # int32 sorted reset slots
    rows: np.ndarray             # int32 [ni + nw, 4]: (local_q, pos, tok, slot)
    row_req_ids: np.ndarray      # uint64 [ni + nw]: full 64-bit private request identity
    ni: int                      # n_import
    nw: int                      # n_write
    s_t: bytes                   # 32 B canonical V3 announce_commitment(rs, incoming_slots, written_slots)
    batch_tag: int
    # Per-row provenance metadata for M_t & 104 B KV records (flat contiguous arrays for C batch hashers)
    import_prod_refs: np.ndarray       # uint8 [ni, 32]
    write_prefix_refs: np.ndarray      # uint8 [nw, 32]
    write_prefix_lens: np.ndarray      # uint32 [nw]
    write_prev_gen_sids: np.ndarray    # uint8 [nw, 32]
    write_prev_gen_steps: np.ndarray   # uint32 [nw]
    write_prev_gen_ords: np.ndarray    # uint32 [nw]
    # Expected import kv_digs from producer (None only in legacy V2 bank mode)
    expected_import_kv_digs: Optional[bytes] = None
    # Map local_q -> local row ordinal of last written token in this step (for StepOutputRow linkage)
    last_row_ord_by_req: Dict[int, int] = field(default_factory=dict)
    last_pos_by_req: Dict[int, int] = field(default_factory=dict)
    req_finished_on_emit: Dict[int, bool] = field(default_factory=dict)
    expected_due_local_qs: set = field(default_factory=set)


class ScheduleV3:
    """Tracks physical KV slots, local post-release resets, incremental prefix hashes, and strict output feedback."""

    def __init__(
        self,
        session_id: bytes,
        unit: str,
        w_root: bytes,
        kv_encoding_tag: int = 0,
        kv_age: Optional[int] = None,
        blocks: int = s3.BLOCKS,
        producer_sources: Optional[Dict[int, dict]] = None,
    ):
        self.session_id = session_id
        self.unit = unit
        self.w_root = w_root
        self.kv_encoding_tag = kv_encoding_tag
        self.age = AGES[unit] if kv_age is None else int(kv_age)
        self.blocks = blocks
        self.producer_sources = producer_sources  # local_q -> real V3 producer metadata dict
        self.tables: Dict[int, List[int]] = {}
        self.lengths: Dict[int, int] = {}
        self.buckets: Dict[int, List[np.ndarray]] = {}
        self.owner = np.full(blocks, -1, np.int32)
        self._owner_mv = memoryview(self.owner)
        self.deadline = np.zeros(blocks * s3.BS, np.int32)
        self.prefix_ref: Dict[int, bytes] = {}
        self.prefix_len: Dict[int, int] = {}
        self._legacy_import_cache: Dict[int, Tuple[np.ndarray, bytes]] = {}
        # Strict expected next generated-token feedback per local_q:
        #   local_q -> (emit_session_id, emit_step, emit_out_ord, pred_pos, emitted_tok)
        self.expected_feedback: Dict[int, Tuple[bytes, int, int, int, int]] = {}
        self.emitted_tokens: Dict[int, List[int]] = {}
        self.active = self.inactive = self.reset = self.t = 0
        self._cur_pref_buf = np.empty((s3.BATCH, 32), dtype=np.uint8)
        self._cur_pref_mv = memoryview(self._cur_pref_buf.ravel())

    def record_emissions(
        self,
        step_t: int,
        outputs: List[c3.StepOutputRow],
        uid_to_local_q: Dict[int, int],
    ) -> None:
        for out in outputs:
            local_q = uid_to_local_q[out.req_id]
            self.emitted_tokens.setdefault(local_q, []).append(out.emitted_tok)
            if not out.is_final:
                self.expected_feedback[local_q] = (
                    self.session_id, step_t, out.out_ord, out.pred_pos, out.emitted_tok
                )

    def make(self, ev: dict, sessions, tokens: np.ndarray) -> StepV3:
        t = ev["step"]
        if t != self.t + 1 or any(ev["obs"]["hit"]) or ev["obs"]["preempted"]:
            raise ValueError("unexpected step, prefix cache hit, or preemption")
        self.t = t

        for q in ev["release"]:
            if q in self.expected_feedback:
                raise ValueError(f"released request {q} with unconsumed expected feedback")
            if len(self.emitted_tokens.get(q, [])) != sessions[q].output:
                raise ValueError(
                    f"early release for request {q}: emitted {len(self.emitted_tokens.get(q, []))} != {sessions[q].output}"
                )
            blocks = self.tables.pop(q)
            n = self.lengths.pop(q)
            self.prefix_ref.pop(q, None)
            self.prefix_len.pop(q, None)
            self.owner[blocks] = -1
            due = t + self.age + 1
            pos = np.arange(n, dtype=np.int32)
            stale = np.asarray(blocks, np.int32)[pos // s3.BS] * s3.BS + pos % s3.BS
            self.buckets.setdefault(due, []).append(stale)
            self.deadline[stale] = due
            self.inactive += n
            self.active -= n

        bind_ev = ev["bind"]
        if bind_ev:
            bind_arr = np.asarray(bind_ev, dtype=np.int32).reshape(-1, 3)
            owner_mv = self._owner_mv
            tables = self.tables
            pref_ref = self.prefix_ref
            pref_len = self.prefix_len
            max_blk = self.blocks
            empty_pref = None
            for q, logical, b in bind_ev:
                if not 0 < b < max_blk or owner_mv[b] != -1:
                    raise ValueError("invalid physical block binding")
                owner_mv[b] = q
                table = tables.get(q)
                if table is None:
                    table = []
                    tables[q] = table
                if logical != len(table):
                    raise ValueError("non-consecutive logical block binding")
                table.append(b)
                if logical == 0:
                    if empty_pref is None:
                        empty_pref = c3.prefix_root_empty()
                    pref_ref[q] = empty_pref
                    pref_len[q] = 0
        else:
            bind_arr = _EMPTY_I32_3

        fills = ev["obs"]["fill"]
        writes = ev["write"]
        if len(writes) != len(self.tables):
            raise ValueError("a request was skipped")

        ni = sum(n for _, _, n in fills) if fills else 0
        nw = len(tokens)
        n_total = ni + nw
        rows = np.empty((n_total, 4), dtype=np.int32)
        row_req_ids = np.empty(n_total, dtype=np.uint64)
        rows[ni:, 2] = tokens
        import_prod_refs = np.zeros((ni, 32), dtype=np.uint8) if ni else _EMPTY_U8_32
        write_prefix_refs = np.empty((nw, 32), dtype=np.uint8)
        write_prefix_lens = np.empty(nw, dtype=np.uint32)
        write_prev_gen_sids = np.zeros((nw, 32), dtype=np.uint8)
        # Assign whole digests without constructing an array for each token.
        prefix_bytes = memoryview(write_prefix_refs.ravel())
        sid_bytes = memoryview(write_prev_gen_sids.ravel())
        write_prev_gen_steps = np.empty(nw, dtype=np.uint32)
        write_prev_gen_steps.fill(c3.NO_PREV_GEN)
        write_prev_gen_ords = np.empty(nw, dtype=np.uint32)
        write_prev_gen_ords.fill(c3.NO_PREV_GEN)
        last_row_ord_by_req: Dict[int, int] = {}
        last_pos_by_req: Dict[int, int] = {}
        req_finished_on_emit: Dict[int, bool] = {}
        expected_due_local_qs: set[int] = set()
        expected_import_kv_chunks: List[bytes] = []

        # Populate imported rows first (positions 0..ni-1)
        i = 0
        imp_slots_contig = _EMPTY_I32
        if fills:
            imp_slots_contig = np.empty(ni, dtype=np.int32)
        for q, pos, n in fills:
            sess = sessions[q]
            if self.lengths.get(q, 0) != pos or n <= 0 or pos != 0 or n != sess.prior:
                raise ValueError("invalid KV import")
            self.lengths[q] = n
            table = self.tables[q]
            p_arr = np.arange(0, n, dtype=np.int32)
            rows[i:i + n, 0] = q
            rows[i:i + n, 1] = p_arr
            rows[i:i + n, 2] = sess.prompt[:n]
            sl_i = np.asarray(table, np.int32)[p_arr // s3.BS] * s3.BS + p_arr % s3.BS
            rows[i:i + n, 3] = sl_i
            imp_slots_contig[i:i + n] = sl_i
            row_req_ids[i:i + n] = np.uint64(sess.req_id)

            if self.producer_sources is not None:
                psrc = self.producer_sources[q]
                arr, cur_pref = c3.import_prod_refs_fast(
                    sess.prompt[:n],
                    psrc["prod_sid"],
                    psrc["prod_steps"],
                    psrc["prod_slots"],
                    self.w_root,
                    self.kv_encoding_tag,
                )
                expected_import_kv_chunks.append(psrc["kv_digs"])
                if sess.source_is_generated:
                    # Cross-session generated-token feedback from producer's emitted first token!
                    self.expected_feedback[q] = (
                        psrc["prod_sid"],
                        int(psrc["first_step"]),
                        int(psrc["first_out_ord"]),
                        n,
                        int(psrc["first_tok"]),
                    )
            else:
                # Legacy V2 read-only bank (no V3 producer manifest): synthetic placeholder refs only
                src_idx = sess.source
                cached = self._legacy_import_cache.get(src_idx)
                if cached is None:
                    prod_sid = c3.blake3.blake3(f"PoE/v3/bank-producer/{src_idx}".encode()).digest()
                    psteps = np.ones(n, dtype=np.uint32)
                    pslots = np.arange(n, dtype=np.uint32)
                    arr, cur_pref = c3.import_prod_refs_fast(
                        sess.prompt[:n], prod_sid, psteps, pslots, self.w_root, self.kv_encoding_tag
                    )
                    cached = (arr, cur_pref)
                    self._legacy_import_cache[src_idx] = cached
                arr, cur_pref = cached

            import_prod_refs[i:i + n] = arr
            self.prefix_ref[q] = cur_pref
            self.prefix_len[q] = n
            i += n

        # Populate local forward write rows (positions ni..ni+nw-1)
        w_slots_contig = np.empty(nw, dtype=np.int32) if nw else _EMPTY_I32
        all_single = nw > 0 and nw == len(writes)
        if all_single:
            # Fast work-avoidance path for single-token-per-request decode steps:
            # identical validation & fail-closed checks, memoryview scalar writes,
            # and one batched AVX-512 prefix_extend call instead of nw Python calls.
            if nw > len(self._cur_pref_buf):
                self._cur_pref_buf = np.empty((nw, 32), dtype=np.uint8)
                self._cur_pref_mv = memoryview(self._cur_pref_buf.ravel())
            rows_mv = memoryview(rows.ravel())
            rids_mv = memoryview(row_req_ids)
            wslots_mv = memoryview(w_slots_contig)
            plens_mv = memoryview(write_prefix_lens)
            pgst_mv = memoryview(write_prev_gen_steps)
            pgo_mv = memoryview(write_prev_gen_ords)
            cp_mv = self._cur_pref_mv
            toks_list = tokens.tolist()
            tables = self.tables
            lengths = self.lengths
            exp_fb = self.expected_feedback
            pref_ref = self.prefix_ref
            pref_len = self.prefix_len
            bs = s3.BS
            ctx_max = s3.CONTEXT

            for w_ord, (q, pos, n) in enumerate(writes):
                sess = sessions[q]
                if lengths.get(q, 0) != pos or n != 1 or pos + 1 > ctx_max:
                    raise ValueError("invalid request position or length")
                lengths[q] = pos + 1
                sl = tables[q][pos // bs] * bs + (pos % bs)
                base = (i + w_ord) * 4
                rows_mv[base] = q
                rows_mv[base + 1] = pos
                rows_mv[base + 3] = sl
                wslots_mv[w_ord] = sl
                rids_mv[i + w_ord] = sess.req_id

                tok_k = toks_list[w_ord]
                prompt_len = len(sess.prompt)
                if pos < prompt_len:
                    if int(sess.prompt[pos]) != tok_k:
                        raise ValueError(f"prompt token mismatch req={q} pos={pos}: {tok_k} != {int(sess.prompt[pos])}")
                    if pos == sess.prior and sess.source_is_generated and q in exp_fb:
                        em = exp_fb.pop(q)
                        if em[3] != pos or em[4] != tok_k:
                            raise ValueError(
                                f"cross-session handoff feedback mismatch req={q} pos={pos}: expected {em[3:5]}, got {(pos, tok_k)}"
                            )
                        sid_bytes[32 * w_ord:32 * (w_ord + 1)] = em[0]
                        pgst_mv[w_ord] = em[1]
                        pgo_mv[w_ord] = em[2]
                else:
                    if q not in exp_fb:
                        raise ValueError(f"missing generated-token feedback for req={q} pos={pos}")
                    em = exp_fb.pop(q)
                    if em[3] != pos or em[4] != tok_k:
                        raise ValueError(
                            f"generated-token feedback mismatch req={q} pos={pos}: expected {em[3:5]}, got {(pos, tok_k)}"
                        )
                    sid_bytes[32 * w_ord:32 * (w_ord + 1)] = em[0]
                    pgst_mv[w_ord] = em[1]
                    pgo_mv[w_ord] = em[2]

                cp_mv[32 * w_ord:32 * (w_ord + 1)] = pref_ref[q]
                nl = pref_len[q] + 1
                pref_len[q] = nl
                plens_mv[w_ord] = nl
                last_row_ord_by_req[q] = w_ord
                last_pos_by_req[q] = pos
                if pos + 1 >= prompt_len:
                    expected_due_local_qs.add(q)
                req_finished_on_emit[q] = (pos + 2 >= prompt_len + sess.output)

            c3.prefix_extend_batch_fast(self._cur_pref_buf[:nw], tokens, out_prefs=write_prefix_refs)
            new_pref_bytes = write_prefix_refs.tobytes()
            for w_ord, (q, _, _) in enumerate(writes):
                pref_ref[q] = new_pref_bytes[32 * w_ord:32 * (w_ord + 1)]
            i += nw
        else:
            w_ord = 0
            for q, pos, n in writes:
                sess = sessions[q]
                if self.lengths.get(q, 0) != pos or n <= 0 or pos + n > s3.CONTEXT:
                    raise ValueError("invalid request position or length")
                self.lengths[q] = pos + n
                table = self.tables[q]
                if n == 1:
                    sl = table[pos // s3.BS] * s3.BS + pos % s3.BS
                    rows[i, 0] = q
                    rows[i, 1] = pos
                    rows[i, 3] = sl
                    w_slots_contig[w_ord] = sl
                    row_req_ids[i] = sess.req_id
                else:
                    p_arr = np.arange(pos, pos + n, dtype=np.int32)
                    rows[i:i + n, 0] = q
                    rows[i:i + n, 1] = p_arr
                    sl_w = np.asarray(table, np.int32)[p_arr // s3.BS] * s3.BS + p_arr % s3.BS
                    rows[i:i + n, 3] = sl_w
                    w_slots_contig[w_ord:w_ord + n] = sl_w
                    row_req_ids[i:i + n] = np.uint64(sess.req_id)

                # Strict input-token & generated-token feedback enforcement (fail closed, Round 08)
                prompt_len = len(sess.prompt)
                if (
                    n > 1
                    and pos + n <= prompt_len
                    and not (sess.source_is_generated and pos <= sess.prior < pos + n and q in self.expected_feedback)
                ):
                    # Exact vectorized prompt check (identical fail-closed error on any token mismatch)
                    if not np.array_equal(rows[i:i + n, 2], sess.prompt[pos:pos + n]):
                        for k in range(n):
                            p_k = pos + k
                            tok_k = int(rows[i + k, 2])
                            if int(sess.prompt[p_k]) != tok_k:
                                raise ValueError(
                                    f"prompt token mismatch req={q} pos={p_k}: {tok_k} != {int(sess.prompt[p_k])}"
                                )
                else:
                    for k in range(n):
                        p_k = pos + k
                        tok_k = int(rows[i + k, 2])
                        if p_k < prompt_len:
                            if int(sess.prompt[p_k]) != tok_k:
                                raise ValueError(
                                    f"prompt token mismatch req={q} pos={p_k}: {tok_k} != {int(sess.prompt[p_k])}"
                                )
                            if p_k == sess.prior and sess.source_is_generated and q in self.expected_feedback:
                                em = self.expected_feedback.pop(q)
                                if em[3] != p_k or em[4] != tok_k:
                                    raise ValueError(
                                        f"cross-session handoff feedback mismatch req={q} pos={p_k}: expected {em[3:5]}, got {(p_k, tok_k)}"
                                    )
                                sid_bytes[32 * (w_ord + k):32 * (w_ord + k + 1)] = em[0]
                                write_prev_gen_steps[w_ord + k] = em[1]
                                write_prev_gen_ords[w_ord + k] = em[2]
                        else:
                            if q not in self.expected_feedback:
                                raise ValueError(f"missing generated-token feedback for req={q} pos={p_k}")
                            em = self.expected_feedback.pop(q)
                            if em[3] != p_k or em[4] != tok_k:
                                raise ValueError(
                                    f"generated-token feedback mismatch req={q} pos={p_k}: expected {em[3:5]}, got {(p_k, tok_k)}"
                                )
                            sid_bytes[32 * (w_ord + k):32 * (w_ord + k + 1)] = em[0]
                            write_prev_gen_steps[w_ord + k] = em[1]
                            write_prev_gen_ords[w_ord + k] = em[2]

                cur_pref = self.prefix_ref[q]
                cur_len = self.prefix_len[q]
                if n == 1:
                    new_pref = c3.prefix_extend(cur_pref, int(rows[i, 2]))
                    prefix_bytes[32 * w_ord:32 * (w_ord + 1)] = new_pref
                    write_prefix_lens[w_ord] = cur_len + 1
                else:
                    pref_chunk, new_pref = c3.prefix_chain_fast(cur_pref, rows[i:i + n, 2])
                    write_prefix_refs[w_ord:w_ord + n] = pref_chunk
                    write_prefix_lens[w_ord:w_ord + n] = np.arange(cur_len + 1, cur_len + n + 1, dtype=np.uint32)

                last_row_ord_by_req[q] = w_ord + n - 1
                last_pos_by_req[q] = pos + n - 1
                w_ord += n
                self.prefix_ref[q] = new_pref
                self.prefix_len[q] = cur_len + n
                if pos + n >= prompt_len:
                    expected_due_local_qs.add(q)
                target_total = prompt_len + sess.output
                req_finished_on_emit[q] = (pos + n + 1 >= target_total)
                i += n

        if i != n_total:
            raise ValueError("incorrect row count")

        self.active += n_total
        if self.inactive:
            if ni:
                self.inactive -= int(np.count_nonzero(self.deadline[imp_slots_contig]))
                self.deadline[imp_slots_contig] = 0
            if nw:
                self.inactive -= int(np.count_nonzero(self.deadline[w_slots_contig]))
                self.deadline[w_slots_contig] = 0

        rs = _EMPTY_I32
        if t in self.buckets:
            cand = np.concatenate(self.buckets.pop(t))
            rs = np.sort(cand[self.deadline[cand] == t])
            self.deadline[rs] = 0
            self.inactive -= len(rs)
            self.reset += len(rs)

        s_t = c3.announce_commitment(rs, imp_slots_contig, w_slots_contig)
        batch_tag = (t << 16) | (nw & 0xFFFF)

        return StepV3(
            t=t,
            release=np.asarray(ev["release"], dtype=np.int32) if ev["release"] else _EMPTY_I32,
            bind=bind_arr,
            inject=np.asarray(fills, dtype=np.int32).reshape(-1, 3) if fills else _EMPTY_I32_3,
            rs=rs,
            rows=rows,
            row_req_ids=row_req_ids,
            ni=ni,
            nw=nw,
            s_t=s_t,
            batch_tag=batch_tag,
            import_prod_refs=import_prod_refs,
            write_prefix_refs=write_prefix_refs,
            write_prefix_lens=write_prefix_lens,
            write_prev_gen_sids=write_prev_gen_sids,
            write_prev_gen_steps=write_prev_gen_steps,
            write_prev_gen_ords=write_prev_gen_ords,
            expected_import_kv_digs=(b"".join(expected_import_kv_chunks) if self.producer_sources is not None and ni > 0 else None),
            last_row_ord_by_req=last_row_ord_by_req,
            last_pos_by_req=last_pos_by_req,
            req_finished_on_emit=req_finished_on_emit,
            expected_due_local_qs=expected_due_local_qs,
        )
