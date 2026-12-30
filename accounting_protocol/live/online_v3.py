"""Accounting Protocol v3 — Live serving observer wiring vLLM, interruptibility, publication, responder, and witness.

Round 08 unified lifecycle:
  - Readiness barrier + ordered b'E' drain via WitnessLinkV3 + ResponderV3.finish() (serialized under s.mu).
  - Earlier commit_gate(step.t) enqueued at end of stage_gpu (after chunked/gated kv_records, before sample_tokens),
    allowing non-blocking l=L replies during sampling / CPU M_t / <0.2 ms ledger root while holding C.
  - Persists complete post-exit artifacts (setup.json, profile.json, keys.bin, requests.json, witness_v3.log,
    witness.receipt, reply_stages_v3.npy, steps/{t}.npz) outside the timed serving interval.
  - Verifies persisted log from disk against external witness.receipt with strict single-socket ordering,
    and checks committed emissions against client output hashes including final tokens.
"""
from __future__ import annotations

import contextlib
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import blake3
import numpy as np
import torch

from accounting_protocol.core import crypto_v3 as c3
from accounting_protocol.kernels import decode_entry_v3 as decode_entry
from accounting_protocol.kernels import dispatch_v3 as dispatch
from accounting_protocol.kernels import gate_v3
from accounting_protocol.kernels import ingress_v3 as ingress
from accounting_protocol.kernels import schedule_v3 as s3
from accounting_protocol.verifier import layout_v3 as lay3
from accounting_protocol.verifier import log_v3 as log3
from accounting_protocol.witness.witness_v3 import WitnessLinkV3, read_witness_log
from . import engine_v3 as e
from . import evidence_v3 as ev3
from . import transfer_v3 as transfer
from .image_v3 import read_setup_json
from .placement_v3 import PlacementV3, ScheduleV3, StepV3
from .responder_v3 import ResponderV3
from .workload_v3 import quantiles


def declared_activation_bytes(n_write: int, n_sampled: int) -> int:
    return 2 * max(n_write * (5120 + 2 * 25600), n_sampled * (5120 + 151936))


class OnlineV3:
    """Brackets synchronous V1 vLLM steps with V3 announcements, interruptible gates, staged publication, and witness."""

    def __init__(
        self,
        llm,
        image,
        gates,
        sessions,
        out: Path,
        *,
        plan=None,
        rate: float = 1.0,
        check: bool = False,
        producer_dir: Optional[Path] = None,
        persist_steps: bool = True,
        poll_step_memory: bool = True,
    ):
        self.runner = e.runner_of(llm)
        self.image = image
        self.gates = gates
        self.sessions = sessions
        self.out = Path(out)
        self.plan = plan
        self.rate = float(rate)
        self.check = bool(check)
        self.producer_dir = Path(producer_dir) if producer_dir is not None else None
        self.persist_steps = bool(persist_steps)
        self.poll_step_memory = poll_step_memory

        self.uid_to_local_q: Dict[int, int] = {}
        for q, s in enumerate(sessions):
            if s.req_id in self.uid_to_local_q:
                raise ValueError(f"duplicate private req_id {s.req_id} across sessions")
            self.uid_to_local_q[int(s.req_id)] = q

        self.producer_sources = (
            ev3.load_producer_sources(self.producer_dir, sessions)
            if self.producer_dir is not None
            else None
        )
        self.image.save_artifacts(self.out)
        ev3.save_sessions(self.out, sessions)

        self.placement = PlacementV3(block_size=s3.BS, fill=True)
        self.ids = self.placement.ids
        self.schedule = ScheduleV3(
            image.session_id,
            image.unit,
            image.w_root,
            kv_encoding_tag=image.setup.kv_encoding_tag,
            kv_age=image.age,
            producer_sources=self.producer_sources,
        )
        self.setup_hash = image.setup.setup_hash()
        self.prev_r = c3.chain_init(self.setup_hash, image.lam0)
        self.t = 0
        self.pending: StepV3 | None = None
        self._last_hidden: torch.Tensor | None = None
        self.receipt: Optional[bytes] = None

        self.combined = s3.enabled(plan)
        self.responder = ResponderV3(gates._ptr, image.chal, L=s3.LAYERS, armed=gates.armed)
        self.responder.self_test()

        self.entry = None
        self.entry_requested = self.combined and image.unit == "decode" and plan.get("decode_entry") is True
        if self.entry_requested and decode_entry.supported(self.runner):
            self.entry = decode_entry.Entry(self.responder)

        self.dispatch = self.pull = None
        if self.combined and plan.get("late_dispatch"):
            if not decode_entry.supported(self.runner):
                raise RuntimeError("coverage schedule requires pinned synchronous V1 GPUModelRunner")
            self.dispatch = dispatch.Dispatch()
            self.pull = ingress.Pull(transfer.host, image.kv)
            self.pull.warm()
        image.publication.warm(gates._ptr)
        # Warm pause gate and commit gate kernels before opening the witness
        gate_v3.gate(gates._ptr, 804)
        self.responder.commit_gate(0)
        torch.cuda.synchronize()

        self.step_plans: Dict[int, lay3.StepPlan] = {}
        self._raw_step_plans: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.step_records: List[Tuple[StepV3, np.ndarray, np.ndarray, np.ndarray, List[c3.StepOutputRow]]] = []
        self.times: List[Tuple[int, int]] = []
        self.intervals: List[Tuple[int, int, int, int, int]] = []
        self.resets: List[Tuple[int, int, int, int, int]] = []
        self.ingress_log: list = []
        self.rows = self.injected = self.outputs_count = 0
        self.low = None
        self._rev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))

        def chunk_gate(gid: int, k: int) -> None:
            gate_v3.gate(gates._ptr, gid)
            if self.combined and k % 64 == 0:
                gates.checkpoint()

        self.reset_gate = lambda k: chunk_gate(s3.RESET_BASE + k, k)
        self.ingress_gate = lambda k: chunk_gate(s3.pull_gate(k) if self.pull is not None else k, k)

    def _announce(self, step: StepV3, so) -> None:
        before = time.perf_counter_ns()
        if self.dispatch is not None:
            self.dispatch.entering()
        if self.entry is None:
            self.responder.announce(
                step.t, step.s_t, n_reset=len(step.rs), n_import=step.ni,
                ingress_chunk=self.image.ingress_chunk,
            )
        else:
            self.entry.announce(step, step.s_t, so)
        self.reset_host_ns = 0
        if len(step.rs):
            host_t = time.perf_counter_ns()
            self._rev[0].record()
            self.image.gated_reset(step.rs, s3.RESET_CHUNK, self.reset_gate)
            self._rev[1].record()
            self.reset_host_ns = time.perf_counter_ns() - host_t
        self.before_ns += time.perf_counter_ns() - before

    def begin(self, so) -> None:
        start = self.begin_ns = time.perf_counter_ns()
        self.before_ns = 0
        r, p = self.runner, self.placement
        ev = p.end(so, r.input_batch, p.begin(so))
        tokens = r.input_ids.np[:so.total_num_scheduled_tokens]
        step = self.schedule.make(ev, self.sessions, tokens)
        self.responder.check()
        if self.pending is not None or step.t != self.t + 1:
            raise RuntimeError("expected synchronous single-step engine")
        self.pending = step
        # Defer Python tuple conversion until post-serving verify_and_report()
        self._raw_step_plans[step.t] = (step.rs, step.rows[:step.ni, 3], step.rows[step.ni:, 3])

        if self.dispatch is None:
            self._announce(step, so)
        if step.ni and not so.has_sync_kv_loads:
            raise RuntimeError("incoming KV would be copied after forward")

        parts, a = [], 0
        for q, _, n in step.inject.tolist():
            parts.append((self.sessions[q].source, step.rows[a:a + n, 3].astype(np.int64)))
            a += n
        chunk = s3.ingress_width(step.ni, self.image.ingress_chunk) if self.combined else self.image.ingress_chunk
        transfer.step = dict(t=step.t, parts=parts, chunk=chunk, gate=self.ingress_gate, log=self.ingress_log)
        if self.dispatch is not None:
            transfer.step.update(
                dispatch=self.dispatch, pull=self.pull,
                prepared=self.pull.prepare(parts) if parts else None,
            )
            self.image.publication.prepare(step)
            clean = self.entry is not None and decode_entry.stable(step, so)
            self.dispatch.arm(bool(parts), None if clean else lambda: self._announce(step, so))
            if clean:
                self._announce(step, so)
        self.sampled = len(ev["write"])
        self.before_ns = time.perf_counter_ns() - start

    def after_execute(self) -> None:
        """Called right after runner.execute_model returns (after lm_head, before sample_tokens)."""
        step = self.pending
        assert step is not None
        if self.dispatch is not None:
            self.dispatch.finish()
            if transfer.step is not None:
                raise RuntimeError("connector did not consume this step")
        if self.entry is not None and self.entry.t is not None:
            raise RuntimeError("model dispatch skipped decode entry close")
        r = self.runner
        hidden = r.execute_model_state.hidden_states[:step.nw]
        self._last_hidden = hidden
        self._after_start_ns = time.perf_counter_ns()
        check_tensors = (
            (r.positions, r.input_ids.gpu, r.input_batch.block_table[0].slot_mapping.gpu)
            if self.check
            else None
        )
        # Round 08: commit_gate(step.t) is enqueued at the END of stage_gpu (before sample_tokens)
        self.image.publication.stage_gpu(
            step, hidden, self.gates._ptr, responder=self.responder, check_tensors=check_tensors,
        )

    def after_sample(self, runner_out) -> None:
        """Called right after runner.sample_tokens returns ModelRunnerOutput with real emitted tokens."""
        step = self.pending
        assert step is not None
        emitted: List[Tuple[int, int]] = []
        if runner_out is not None and getattr(runner_out, "req_ids", None) and getattr(runner_out, "sampled_token_ids", None):
            for rid, toks in zip(runner_out.req_ids, runner_out.sampled_token_ids, strict=True):
                if len(toks):
                    if rid not in self.ids:
                        raise ValueError(f"emitted token for unmapped request id {rid!r}")
                    if len(toks) != 1:
                        raise ValueError(f"unexpected sampled token count {len(toks)} for {rid!r}")
                    emitted.append((self.ids[rid], int(toks[0])))

        if self.check:
            self.image.publication.verify_staged_placement(step)

        lam_t, m_t, r_t, out_rows, recs_u8, kvds_u8, aux_u8 = self.image.publication.finalize_commit(
            step,
            self.prev_r,
            self.responder,
            emitted,
            gen_settings_tag=0,
            already_synced=True,
            expected_due_local_qs=step.expected_due_local_qs,
            expected_import_kv_digs=step.expected_import_kv_digs,
            commit_gate_in_finalize=False,
        )

        self.schedule.record_emissions(step.t, out_rows, self.uid_to_local_q)
        self.prev_r = r_t
        self.responder.commit(step.t, lam_t, step.nw, m_t, r_t)
        if self.dispatch is not None:
            self.dispatch.published()

        if self.persist_steps:
            self.step_records.append((step, recs_u8, kvds_u8, aux_u8, out_rows))

        self.t = step.t
        self.pending = None
        self._last_hidden = None
        self.rows += len(step.rows)
        self.injected += step.ni
        self.outputs_count += len(out_rows)
        rs = step.rs
        self.resets.append((
            step.t, len(rs),
            int(self._rev[0].elapsed_time(self._rev[1]) * 1e6) if len(rs) else 0,
            self.image.publication.meta_reset_ns() if len(rs) else 0,
            self.reset_host_ns,
        ))
        # Diagnostic only. Driver queries can stall when a peer process exits.
        # The image budget is checked separately during setup.
        if self.poll_step_memory:
            free = torch.cuda.mem_get_info()[0]
            if self.low is None or free < self.low[0]:
                self.low = (free, step.t, torch.cuda.memory_reserved(), torch.cuda.memory_allocated())
        end = time.perf_counter_ns()
        self.times.append((self.before_ns, end - self._after_start_ns))
        self.intervals.append((end, self.schedule.active, self.schedule.inactive, declared_activation_bytes(step.nw, self.sampled), step.nw))

    @contextlib.contextmanager
    def installed(self):
        r = self.runner
        orig_exec, orig_prep, orig_sample = r.execute_model, r._prepare_inputs, r.sample_tokens

        def prepare(scheduler_output, *args, **kwargs):
            result = orig_prep(scheduler_output, *args, **kwargs)
            self.begin(scheduler_output)
            return result

        def execute(*args, **kwargs):
            try:
                if self.dispatch is not None:
                    dispatch.preflight(args[0] if args else kwargs.get("scheduler_output"))
                res = orig_exec(*args, **kwargs)
                self.after_execute()
                return res
            except BaseException:
                self.responder.abort()
                if self.dispatch is not None:
                    self.dispatch.published()
                raise

        def sample(*args, **kwargs):
            try:
                out = orig_sample(*args, **kwargs)
                self.after_sample(out)
                return out
            except BaseException:
                self.responder.abort()
                if self.dispatch is not None:
                    self.dispatch.published()
                raise

        entry_ctx = self.entry.installed(r) if self.entry is not None else contextlib.nullcontext()
        disp_ctx = self.dispatch.installed(r) if self.dispatch is not None else contextlib.nullcontext()
        self.log_path = self.out / "witness_v3.log"
        with entry_ctx, disp_ctx:
            self.link = WitnessLinkV3(
                self.log_path, self.image.lam0, self.setup_hash, rate_hz=self.rate, reader=False,
            )
            r._prepare_inputs, r.execute_model, r.sample_tokens = prepare, execute, sample
            torch.cuda.reset_peak_memory_stats()
            try:
                # Readiness barrier already completed; start responder and open observation window
                self.link.start(self.responder)
                self.start = time.perf_counter_ns()
                yield self
                self.stop = time.perf_counter_ns()
                if self.pending is not None:
                    raise ValueError("missing sampler result at end of serving")
                # Ordered end-of-observation marker sent under responder mutex; drains racing reply
                self.receipt = self.link.finish(self.responder)
            except BaseException:
                self.responder.abort()
                raise
            finally:
                if self.dispatch is not None:
                    self.dispatch.published()
                r._prepare_inputs, r.execute_model, r.sample_tokens = orig_prep, orig_exec, orig_sample
                try:
                    self.responder.stop()
                finally:
                    self.link.close()
            self.responder.check()
        self.stages = self.responder.stages()
        self.rsp_stats = self.responder.stats()
        np.save(self.out / "reply_stages_v3.npy", self.stages)
        self.responder.reset()

    def persist_evidence(self) -> None:
        """Write private per-step archives to steps/{t}.npz outside the timed serving interval."""
        if not self.persist_steps:
            return
        steps_dir = self.out / "steps"
        steps_dir.mkdir(exist_ok=True)
        for step, recs_u8, kvds_u8, aux_u8, out_rows in self.step_records:
            ev3.save_step_archive(steps_dir, step, recs_u8, kvds_u8, aux_u8, out_rows, self.uid_to_local_q)

    def export_bank(self) -> List[dict]:
        """Export intact resident complete prompts after timed serving and witness closure."""
        return ev3.export_producer_bank(self.out, self.image, self.sessions, self.step_records, self.uid_to_local_q)

    def verify_and_report(self, work_res: Optional[dict] = None) -> dict:
        """Persist step archives, verify client output consistency, and audit persisted witness log from disk."""
        self.persist_evidence()
        if self.schedule.expected_feedback:
            raise ValueError(f"unconsumed expected generated-token feedback: {list(self.schedule.expected_feedback)}")
        if work_res is not None:
            emitted_hashes = [
                blake3.blake3(np.asarray(self.schedule.emitted_tokens.get(q, []), dtype="<i4").tobytes()).hexdigest()
                for q in range(len(self.sessions))
            ]
            if emitted_hashes != work_res["output_hashes"]:
                raise ValueError("committed emissions differ from client-visible output hashes")
            if self.t != work_res["steps"]:
                raise ValueError(f"commit count {self.t} != workload steps {work_res['steps']}")
            if self.rows - self.injected != work_res["forward_tokens"] or self.injected != work_res["injected_tokens"]:
                raise ValueError("committed row totals differ from workload totals")

        # Materialize StepPlan tuples outside the timed serving interval for witness-log verification
        for st_t, (rs_a, imp_a, w_a) in self._raw_step_plans.items():
            if st_t not in self.step_plans:
                self.step_plans[st_t] = lay3.StepPlan(
                    reset_slots=tuple(rs_a.tolist()),
                    incoming_slots=tuple(imp_a.tolist()),
                    written_slots=tuple(w_a.tolist()),
                )

        # Reopen from persisted setup.json + external witness.receipt (not in-memory roots!)
        persisted_setup = read_setup_json(self.out / "setup.json")
        external_receipt = (self.out / "witness.receipt").read_bytes()
        assert self.receipt is None or external_receipt == self.receipt
        wlog = read_witness_log(self.log_path, persisted_setup)
        timing = log3.TimingPolicy(
            d1_ns=15_000_000, d2_ns=50_000_000, hard_close_ns=500_000_000,
            max_slightly_late=1000, max_very_late=1000,
        )
        pub = log3.verify_public_log(
            wlog,
            timing,
            expected_receipt=external_receipt,
            step_plans=self.step_plans,
            strict_single_socket=True,
        )
        if not pub.ok:
            raise RuntimeError(f"V3 live witness log FAILED public verification: {pub.errors}")
        if len(pub.commits_by_step) != self.t:
            raise RuntimeError(f"commit count mismatch: {len(pub.commits_by_step)} != {self.t}")
        if pub.commits_by_step[self.t].r_t != self.prev_r:
            raise RuntimeError("final chain R_t mismatch against sealed witness log")

        reply_ms = [c.latency_ns / 1e6 for c in pub.challenges]
        before, after = np.array(self.times).T / 1e6 if self.times else (np.array([]), np.array([]))
        ends, act, stale, decl, nw = np.asarray(self.intervals, np.int64).T
        dt = np.diff(np.r_[self.start, ends])
        avg = lambda vals: float(np.average(vals, weights=dt))
        kv_slot_bytes = s3.LAYERS * s3.SLOT
        progs = Counter((c.l, c.r_done > 0, c.i_done > 0) for c in pub.challenges)
        return dict(
            protocol_version="v3",
            producer_provenance=("live_v3_producer" if self.producer_dir is not None else "legacy_v2_bank_or_none"),
            public_log_ok=pub.ok,
            receipt=external_receipt.hex(),
            commitments=self.t,
            rows=self.rows,
            injected=self.injected,
            outputs_committed=self.outputs_count,
            challenges=len(reply_ms),
            reply_ms=quantiles(reply_ms),
            max_reply_ms=max(reply_ms, default=None),
            min_reply_ms=min(reply_ms, default=None),
            max_span_b0_ms=pub.max_span_ns / 1e6,
            window_ms=(wlog.end_ns - wlog.start_ns) / 1e6,
            serving_ms=(self.stop - self.start) / 1e6,
            on_time=pub.on_time_count,
            slightly_late=pub.slightly_late_count,
            very_late=pub.very_late_count,
            gpu_challenge_ms=quantiles(self.stages[:, 12] / 1e6) if len(self.stages) else {},
            responder_stats=getattr(self, "rsp_stats", {}),
            progress_kinds={str(k): v for k, v in progs.items()},
            before_step_ms=quantiles(before),
            after_step_ms=quantiles(after),
            max_before_ms=float(before.max()) if len(before) else 0.0,
            max_after_ms=float(after.max()) if len(after) else 0.0,
            reset_rows=int(self.schedule.reset),
            active_kv_gib=avg(act) * kv_slot_bytes / (1 << 30),
            inactive_kv_gib=avg(stale) * kv_slot_bytes / (1 << 30),
            declared_activation_mib=avg(decl) / (1 << 20),
            poll_step_memory=self.poll_step_memory,
            min_free_mib=(self.low[0] / (1 << 20)) if self.low else None,
            witness_log_bytes=self.log_path.stat().st_size,
            memory=self.image.memory,
        )
