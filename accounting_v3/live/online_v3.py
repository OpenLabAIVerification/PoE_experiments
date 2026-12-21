"""Accounting Protocol v3 — Live serving observer wiring vLLM, interruptibility, publication, responder, and witness."""
from __future__ import annotations

import contextlib
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from accounting_v3.core import crypto_v3 as c3
from accounting_v3.kernels import decode_entry_v3 as decode_entry
from accounting_v3.kernels import dispatch_v3 as dispatch
from accounting_v3.kernels import gate_v3
from accounting_v3.kernels import ingress_v3 as ingress
from accounting_v3.kernels import schedule_v3 as s3
from accounting_v3.verifier import layout_v3 as lay3
from accounting_v3.verifier import log_v3 as log3
from accounting_v3.witness.witness_v3 import WitnessLinkV3, read_witness_log
from . import engine_v3 as e
from . import transfer_v3 as transfer
from .placement_v3 import PlacementV3, ScheduleV3, StepV3
from .responder_v3 import ResponderV3
from .workload_v3 import quantiles


def declared_activation_bytes(n_write: int, n_sampled: int) -> int:
    return 2 * max(n_write * (5120 + 2 * 25600), n_sampled * (5120 + 151936))


class OnlineV3:
    """Brackets synchronous V1 vLLM steps with V3 announcements, interruptible gates, staged publication, and witness."""

    def __init__(self, llm, image, gates, sessions, out: Path, *, plan=None, rate: float = 1.0, check: bool = False):
        self.runner = e.runner_of(llm)
        self.image = image
        self.gates = gates
        self.sessions = sessions
        self.out = Path(out)
        self.plan = plan
        self.rate = float(rate)
        self.check = bool(check)

        self.placement = PlacementV3(block_size=s3.BS, fill=True)
        self.ids = self.placement.ids
        self.schedule = ScheduleV3(
            image.session_id, image.unit, image.w_root, kv_encoding_tag=image.setup.kv_encoding_tag
        )
        self.setup_hash = image.setup.setup_hash()
        self.prev_r = c3.chain_init(self.setup_hash, image.lam0)
        self.t = 0
        self.pending: StepV3 | None = None
        self._last_hidden: torch.Tensor | None = None

        self.combined = s3.enabled(plan)
        self.responder = ResponderV3(gates._ptr, image.chal, L=s3.LAYERS)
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
        else:
            image.publication.warm(gates._ptr)

        self.step_plans: Dict[int, lay3.StepPlan] = {}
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
        self.step_plans[step.t] = lay3.StepPlan(
            reset_slots=tuple(int(x) for x in step.rs),
            incoming_slots=tuple(int(x) for x in step.rows[:step.ni, 3]),
            written_slots=tuple(int(x) for x in step.rows[step.ni:, 3]),
        )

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
        """Called right after runner.execute_model returns (before sample_tokens clears execute_model_state)."""
        step = self.pending
        assert step is not None
        if self.dispatch is not None:
            self.dispatch.finish()
            if transfer.step is not None:
                raise RuntimeError("connector did not consume this step")
        if self.entry is not None and self.entry.t is not None:
            raise RuntimeError("model dispatch skipped decode entry close")
        hidden = self.runner.execute_model_state.hidden_states[:step.nw]
        self._last_hidden = hidden
        self._after_start_ns = time.perf_counter_ns()
        self.image.publication.stage_gpu(step, hidden, self.gates._ptr)

    def after_sample(self, runner_out) -> None:
        """Called right after runner.sample_tokens returns ModelRunnerOutput with real emitted tokens."""
        step = self.pending
        assert step is not None
        emitted: List[Tuple[int, int]] = []
        if runner_out is not None and getattr(runner_out, "req_ids", None) and getattr(runner_out, "sampled_token_ids", None):
            for rid, toks in zip(runner_out.req_ids, runner_out.sampled_token_ids):
                q_id = self.ids.get(rid)
                if q_id is not None and toks:
                    emitted.append((q_id, int(toks[0])))

        lam_t, m_t, r_t, out_rows = self.image.publication.finalize_commit(
            step, self.prev_r, self.responder, emitted, gen_settings_tag=0, already_synced=True,
        )
        if self.check:
            r = self.runner
            for i, x in enumerate((r.positions, r.input_ids.gpu, r.input_batch.block_table[0].slot_mapping.gpu), 1):
                np.testing.assert_array_equal(x[:step.nw].cpu().numpy(), step.rows[step.ni:, i])

        self.schedule.record_emissions(step.t, out_rows)
        self.prev_r = r_t
        self.responder.commit(step.t, lam_t, step.nw, m_t, r_t)
        if self.dispatch is not None:
            self.dispatch.published()

        self.t = step.t
        self.pending = None
        self._last_hidden = None
        self.rows += len(step.rows)
        self.injected += step.ni
        self.outputs_count += len(out_rows)
        rs = step.rs
        self.resets.append((
            step.t, len(rs),
            int(self._rev[0].elapsed_time(self._rev[1]) * 1e6),
            self.image.publication.meta_reset_ns(),
            self.reset_host_ns,
        ))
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
            self.responder.start(self.link.socket.fileno())
            r._prepare_inputs, r.execute_model, r.sample_tokens = prepare, execute, sample
            torch.cuda.reset_peak_memory_stats()
            try:
                self.start = time.perf_counter_ns()
                yield self
            finally:
                self.stop = time.perf_counter_ns()
                r._prepare_inputs, r.execute_model, r.sample_tokens = orig_prep, orig_exec, orig_sample
                try:
                    self.responder.stop()
                finally:
                    self.link.close()
            self.responder.check()
        self.stages = self.responder.stages()
        np.save(self.out / "reply_stages_v3.npy", self.stages)
        self.responder.reset()

    def verify_and_report(self) -> dict:
        """Run V3 offline verifier (log_v3.verify_public_log) directly over the sealed witness log and report metrics."""
        wlog = read_witness_log(self.log_path, self.image.setup)
        timing = log3.TimingPolicy(
            d1_ns=15_000_000, d2_ns=50_000_000, hard_close_ns=500_000_000,
            max_slightly_late=1000, max_very_late=1000,
        )
        pub = log3.verify_public_log(
            wlog, timing,
            expected_f_kv=self.image.f_kv_root,
            expected_f_pad=self.image.f_pad_root,
            step_plans=self.step_plans,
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
            public_log_ok=pub.ok,
            receipt=wlog.receipt.hex(),
            commitments=self.t,
            rows=self.rows,
            injected=self.injected,
            outputs_committed=self.outputs_count,
            challenges=len(reply_ms),
            reply_ms=quantiles(reply_ms),
            max_reply_ms=max(reply_ms, default=None),
            min_reply_ms=min(reply_ms, default=None),
            gpu_challenge_ms=quantiles(self.stages[:, 12] / 1e6) if len(self.stages) else {},
            progress_summary={str(k): v for k, v in progs.items()},
            step_ms=quantiles(dt / 1e6),
            max_step_ms=float(dt.max() / 1e6),
            reset_slots=self.schedule.reset,
            median_before_ms=float(np.median(before)) if len(before) else 0.0,
            median_after_ms=float(np.median(after)) if len(after) else 0.0,
            witness_bytes=self.log_path.stat().st_size,
            average_active_bytes=kv_slot_bytes * avg(act),
            average_inactive_bytes=kv_slot_bytes * avg(stale),
            average_declared_bytes=avg(decl),
            setup_memory=self.image.memory,
            end_memory=self.image.measure(),
            serving_memory=dict(
                min_free=self.low[0] if self.low else None,
                min_free_step=self.low[1] if self.low else None,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            ),
        )
