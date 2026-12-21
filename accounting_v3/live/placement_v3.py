"""Accounting Protocol v3 — Standalone vLLM placement observer & local post-release reset schedule.

Drops V2's AgePolicy, E_t, restores, stair_hash, events_hash, and offload paths.
Tracks per-request incremental prefix_ref/prefix_len and cross-step generated-token feedback
so V3's selectively openable M_t binds real StepLocalRow, StepImportRow, and StepOutputRow entries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from accounting_v3.core import crypto_v3 as c3
from accounting_v3.kernels import schedule_v3 as s3

LIFE = {"prefill": 8, "decode": 2048}
AGES = {"prefill": 0, "decode": 256}  # Local post-release reset grace period (engine policy, NOT on wire)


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
    release: np.ndarray          # int32 released req_ids
    inject: np.ndarray           # int32 [k, 3]: (req_id, pos, count)
    rs: np.ndarray               # int32 sorted reset slots
    rows: np.ndarray             # int32 [n_import + n_write, 4]: (req_id, pos, tok, slot)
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
    # Map req_id -> local row ordinal of last written token in this step (for StepOutputRow linkage)
    last_row_ord_by_req: Dict[int, int] = field(default_factory=dict)
    last_pos_by_req: Dict[int, int] = field(default_factory=dict)
    req_finished_on_emit: Dict[int, bool] = field(default_factory=dict)


class ScheduleV3:
    """Tracks physical KV slots, local post-release resets, incremental prefix hashes, and output feedback."""

    def __init__(
        self,
        session_id: bytes,
        unit: str,
        w_root: bytes,
        kv_encoding_tag: int = 0,
        kv_age: Optional[int] = None,
        blocks: int = s3.BLOCKS,
    ):
        self.session_id = session_id
        self.unit = unit
        self.w_root = w_root
        self.kv_encoding_tag = kv_encoding_tag
        self.life = LIFE[unit]
        self.age = AGES[unit] if kv_age is None else kv_age
        self.blocks = blocks
        self.tables: Dict[int, List[int]] = {}
        self.lengths: Dict[int, int] = {}
        self.starts: Dict[int, int] = {}
        self.buckets: Dict[int, List[np.ndarray]] = {}
        self.owner = np.full(blocks, -1, np.int32)
        self.deadline = np.zeros(blocks * s3.BS, np.int32)
        self.prefix_ref: Dict[int, bytes] = {}
        self.prefix_len: Dict[int, int] = {}
        self._import_cache: Dict[int, Tuple[np.ndarray, bytes]] = {}
        # Last emitted token metadata per request: req_id -> (emit_session_id, emit_step, emit_out_ord, pred_pos, tok)
        self.last_emitted: Dict[int, Tuple[bytes, int, int, int, int]] = {}
        self.active = self.inactive = self.reset = self.t = 0

    def record_emissions(self, step_t: int, outputs: List[c3.StepOutputRow]) -> None:
        for out in outputs:
            self.last_emitted[out.req_id] = (self.session_id, step_t, out.out_ord, out.pred_pos, out.emitted_tok)

    def make(self, ev: dict, sessions, tokens: np.ndarray, bank_meta: Optional[dict] = None) -> StepV3:
        t = ev["step"]
        if t != self.t + 1 or any(ev["obs"]["hit"]) or ev["obs"]["preempted"]:
            raise ValueError("unexpected step, prefix cache hit, or preemption")
        self.t = t
        for q in ev["release"]:
            blocks = self.tables.pop(q)
            n = self.lengths.pop(q)
            self.starts.pop(q)
            self.prefix_ref.pop(q, None)
            self.prefix_len.pop(q, None)
            self.last_emitted.pop(q, None)
            self.owner[blocks] = -1
            due = t + self.age + 1
            pos = np.arange(n, dtype=np.int32)
            stale = np.asarray(blocks, np.int32)[pos // s3.BS] * s3.BS + pos % s3.BS
            self.buckets.setdefault(due, []).append(stale)
            self.deadline[stale] = due
            self.inactive += n
            self.active -= n

        for q, logical, b in ev["bind"]:
            if not 0 < b < self.blocks or self.owner[b] != -1:
                raise ValueError("invalid physical block binding")
            self.owner[b] = q
            table = self.tables.setdefault(q, [])
            if logical != len(table):
                raise ValueError("non-consecutive logical block binding")
            table.append(b)
            self.starts.setdefault(q, t)
            self.prefix_ref.setdefault(q, c3.prefix_root_empty())
            self.prefix_len.setdefault(q, 0)

        fills = ev["obs"]["fill"]
        writes = ev["write"]
        if len(writes) != len(self.tables):
            raise ValueError("a request was skipped")

        ni = sum(n for _, _, n in fills)
        nw = len(tokens)
        rows = np.empty((ni + nw, 4), dtype=np.int32)
        rows[ni:, 2] = tokens
        import_prod_refs = np.zeros((ni, 32), dtype=np.uint8)
        write_prefix_refs = np.empty((nw, 32), dtype=np.uint8)
        write_prefix_lens = np.empty(nw, dtype=np.uint32)
        write_prev_gen_sids = np.zeros((nw, 32), dtype=np.uint8)
        write_prev_gen_steps = np.full(nw, c3.NO_PREV_GEN, dtype=np.uint32)
        write_prev_gen_ords = np.full(nw, c3.NO_PREV_GEN, dtype=np.uint32)
        last_row_ord_by_req: Dict[int, int] = {}
        last_pos_by_req: Dict[int, int] = {}
        req_finished_on_emit: Dict[int, bool] = {}

        # Populate imported rows first (positions 0..ni-1) using C+OpenMP import_prod_refs_fast
        i = 0
        for q, pos, n in fills:
            if self.lengths.get(q, 0) != pos or n <= 0 or pos != 0 or n != sessions[q].prior:
                raise ValueError("invalid KV import")
            self.lengths[q] = n
            table = self.tables[q]
            p_arr = np.arange(0, n, dtype=np.int32)
            rows[i:i + n, 0] = q
            rows[i:i + n, 1] = p_arr
            rows[i:i + n, 2] = sessions[q].prompt[:n]
            rows[i:i + n, 3] = np.asarray(table, np.int32)[p_arr // s3.BS] * s3.BS + p_arr % s3.BS
            src_idx = sessions[q].source
            cached = self._import_cache.get(src_idx)
            if cached is None:
                prod_sid = c3.blake3.blake3(f"PoE/v3/bank-producer/{src_idx}".encode()).digest()
                arr, cur_pref = c3.import_prod_refs_fast(
                    sessions[q].prompt[:n], prod_sid, 1, self.w_root, self.kv_encoding_tag
                )
                cached = (arr, cur_pref)
                self._import_cache[src_idx] = cached
            arr, cur_pref = cached
            import_prod_refs[i:i + n] = arr
            self.prefix_ref[q] = cur_pref
            self.prefix_len[q] = n
            i += n

        # Populate local forward write rows (positions ni..ni+nw-1) using C prefix_chain_fast
        w_ord = 0
        for q, pos, n in writes:
            if (
                self.lengths.get(q, 0) != pos
                or t - self.starts[q] >= self.life
                or n <= 0
                or pos + n > s3.CONTEXT
            ):
                raise ValueError("invalid request position or lifetime")
            self.lengths[q] = pos + n
            table = self.tables[q]
            if n == 1:
                rows[i, 0] = q
                rows[i, 1] = pos
                rows[i, 3] = table[pos // s3.BS] * s3.BS + pos % s3.BS
            else:
                p_arr = np.arange(pos, pos + n, dtype=np.int32)
                rows[i:i + n, 0] = q
                rows[i:i + n, 1] = p_arr
                rows[i:i + n, 3] = np.asarray(table, np.int32)[p_arr // s3.BS] * s3.BS + p_arr % s3.BS

            cur_pref = self.prefix_ref[q]
            cur_len = self.prefix_len[q]
            pref_chunk, new_pref = c3.prefix_chain_fast(cur_pref, rows[i:i + n, 2])
            write_prefix_refs[w_ord:w_ord + n] = pref_chunk
            write_prefix_lens[w_ord:w_ord + n] = np.arange(cur_len + 1, cur_len + n + 1, dtype=np.uint32)

            em = self.last_emitted.get(q)
            if em is not None and em[3] == pos and em[4] == int(rows[i, 2]):
                write_prev_gen_sids[w_ord] = np.frombuffer(em[0], dtype=np.uint8)
                write_prev_gen_steps[w_ord] = em[1]
                write_prev_gen_ords[w_ord] = em[2]

            last_row_ord_by_req[q] = w_ord + n - 1
            last_pos_by_req[q] = pos + n - 1
            w_ord += n
            self.prefix_ref[q] = new_pref
            self.prefix_len[q] = cur_len + n
            target_total = len(sessions[q].prompt) + sessions[q].output
            req_finished_on_emit[q] = (pos + n + 1 >= target_total)
            i += n

        if i != len(rows):
            raise ValueError("incorrect row count")

        sl = rows[:, 3]
        self.active += len(rows)
        self.inactive -= int(np.count_nonzero(self.deadline[sl]))
        self.deadline[sl] = 0

        rs = np.empty(0, dtype=np.int32)
        if t in self.buckets:
            cand = np.concatenate(self.buckets.pop(t))
            rs = np.sort(cand[self.deadline[cand] == t])
            self.deadline[rs] = 0
            self.inactive -= len(rs)
            self.reset += len(rs)

        incoming_slots = rows[:ni, 3]
        written_slots = rows[ni:, 3]
        s_t = c3.announce_commitment(rs, incoming_slots, written_slots)
        batch_tag = (t << 16) | (nw & 0xFFFF)

        return StepV3(
            t=t,
            release=np.asarray(ev["release"], dtype=np.int32),
            inject=np.asarray(fills, dtype=np.int32).reshape(-1, 3),
            rs=rs,
            rows=rows,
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
            last_row_ord_by_req=last_row_ord_by_req,
            last_pos_by_req=last_pos_by_req,
            req_finished_on_emit=req_finished_on_emit,
        )
