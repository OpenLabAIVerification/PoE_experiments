"""Bracketing real forwards with SPEC announcements, gates and commitments.

Replies come from the native responder (responder.py), not from Python. The engine's thread announces each step
through it, places the commit gate (gate -1) after the forward and sends the commit through it."""
from collections import Counter
import contextlib
import time

import numpy as np
import torch

import b3k
import combined
import decode_entry
import dispatch
from image import AGES, KV_BYTES
from responder import Responder
from state import Schedule
import transfer
from vllm_obs.record import Placement
from vllm_obs.serve import runner_of
from witness_proc import Link
import witness_log
from workload import quantiles


def declared(n, sampled):
    # Conservative BF16 residual and gate_up output only. No credit for
    # intermediates that might be fused into a quantization op, or graph padding.
    return 2 * max(n * (5120 + 2 * 25600), sampled * (5120 + 151936))


class Online:
    def __init__(self, llm, image, gates, sessions, out, *, rate=1.0, check=False):
        self.runner, self.image, self.gates = runner_of(llm), image, gates
        self.sessions, self.out, self.rate, self.check = sessions, out, rate, check
        self.placement = Placement(fill=True)
        self.ids = self.placement.ids
        unit = image.public["replay"]["unit"]
        self.schedule = Schedule(unit, AGES[unit])
        self.prev, self.t = image.genesis, 0
        self.roots = []
        self.pending = None
        self.offsets = [0]
        self.times, self.intervals = [], []
        self.rows = self.injected = 0
        plan = image.public["engine"].get("decode_attention_cut")
        self.combined = combined.enabled(plan)
        self.responder = Responder.for_image(image, gates, p2=self.combined)
        self.entry = None
        self.entry_requested = self.combined and unit == "decode" and plan.get("decode_entry") is True
        if self.entry_requested:
            combined.validate(plan, unit)
            if decode_entry.supported(self.runner):
                self.entry = decode_entry.Entry(self.responder)
        self.dispatch = self.pull = None
        if self.combined and plan.get("late_dispatch"):
            from ingress import Pull
            combined.validate(plan, unit)
            if not decode_entry.supported(self.runner) or image.publication is None:
                raise RuntimeError("coverage requires the pinned synchronous V1 runner")
            self.dispatch = dispatch.Dispatch()
            self.pull = Pull(transfer.host, image.kv)
            self.pull.warm()
            image.publication.warm(gates._ptr)
        # Diagnostics: per step the resets' stream time, and the lowest free device memory between steps.
        self.resets, self.low, self.clock = [], None, []
        self._rev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        gate = b3k.ext().gate
        def chunk_gate(gid, k):
            gate(gates._ptr, gid)
            if self.combined and k % 64 == 0:
                gates.checkpoint()
        self.reset_gate = lambda k: chunk_gate(combined.RESET_BASE + k, k)
        self.ingress_gate = lambda k: chunk_gate(combined.pull_gate(k) if self.pull is not None else k, k)
        self.ingress = []

    def _announce(self, step, sched, so):
        before = time.perf_counter_ns()
        if self.dispatch is not None:
            self.dispatch.entering()
        # Waits only while a reply between steps is being answered.
        if self.entry is None:
            self.responder.announce(step.t, sched)
        else:
            self.entry.announce(step, sched, so)
        # Connector ingestion and the model follow on this same stream.
        host = time.perf_counter_ns()
        self._rev[0].record()
        if self.combined:
            self.image.seeds.gated_reset(step.rs, combined.RESET_CHUNK, self.reset_gate)
        else:
            self.image.reset(step.rs)
        self._rev[1].record()
        self.reset_host_ns = time.perf_counter_ns() - host
        self.before_ns += time.perf_counter_ns() - before

    def begin(self, so):
        start = self.begin_ns = time.perf_counter_ns()
        self.before_ns = 0
        r, p = self.runner, self.placement
        ev = p.end(so, r.input_batch, p.begin(so))
        tokens = r.input_ids.np[:so.total_num_scheduled_tokens]
        step = self.schedule.make(ev, self.sessions, tokens)
        sched = step.announcement(self.image.kp, self.prev)
        self.responder.check()
        if self.pending is not None or step.t != self.t+1:
            raise RuntimeError("expected synchronous single-step engine")
        self.pending = step
        if self.dispatch is None:
            self._announce(step, sched, so)
        # The connector (transfer.py) copies the received rows in this order, with a pause gate after each chunk.
        if step.ni and not so.has_sync_kv_loads:
            raise RuntimeError("incoming KV would be copied after the forward")
        parts, a = [], 0
        for q, _, n in step.inject.tolist():
            parts.append((self.sessions[q].source, step.rows[a:a+n, 3].astype(np.int64)))
            a += n
        chunk = self.image.ingress_chunk
        if self.combined:
            chunk = combined.ingress_width(step.ni, chunk)
        if (self.pull is None and self.gates.cut is not None and self.gates.cut.plan.get("gemm_gates")
                and chunk and step.ni > 803*chunk):
            raise ValueError("incoming gate would overlap the first QKV gate")
        transfer.step = dict(t=step.t, parts=parts, chunk=chunk, gate=self.ingress_gate,
                             log=self.ingress)
        if self.dispatch is not None:
            transfer.step.update(dispatch=self.dispatch, pull=self.pull,
                                 prepared=self.pull.prepare(parts) if parts else None)
            self.image.publication.prepare(step)
            # Keep v2's early, answerable entry for clean decode. For every other
            # step, prepare everything possible before announcing and resetting.
            clean = self.entry is not None and decode_entry.stable(step, so)
            self.dispatch.arm(bool(parts), None if clean else lambda: self._announce(step, sched, so))
            if clean:
                self._announce(step, sched, so)
        self.sampled = len(ev["write"])
        self.before_ns = time.perf_counter_ns() - start

    def finish(self):
        step, r = self.pending, self.runner
        if self.dispatch is not None:
            self.dispatch.finish()
            if transfer.step is not None:
                raise RuntimeError("connector did not consume this step")
        if self.entry is not None and self.entry.t is not None:
            raise RuntimeError("model dispatch skipped the decode entry close")
        n = len(step.rows) - step.ni
        hidden = r.execute_model_state.hidden_states[:n]
        start = time.perf_counter_ns()
        # Gate -1 on the forward's stream, then the commit kernels: a nonce that reaches the
        # prover before the GPU passes it is answered at -1, with the state before the commit.
        if self.dispatch is None:
            self.responder.commit_gate(step.t)
            ledger = self.image.commit(step, hidden)
        else:
            ledger, chain = self.image.publication.commit(step, hidden, self.prev, self.responder, self.gates._ptr)
        # The commit synchronizes the forward's stream: with the native responder there is no separate
        # synchronization after the forward, so this clock point includes the commit kernels.
        synced = time.perf_counter_ns()
        if self.check:
            for i, x in enumerate((r.positions, r.input_ids.gpu, r.input_batch.block_table[0].slot_mapping.gpu), 1):
                np.testing.assert_array_equal(x[:n].cpu().numpy(), step.rows[-n:, i])
        self.prev = step.commit(self.image.kp, self.prev, ledger) if self.dispatch is None else chain
        self.responder.commit(step.t, self.prev)
        if self.dispatch is not None:
            self.dispatch.published()
        self.t, self.pending = step.t, None
        rs = step.rs
        self.resets.append((step.t, len(rs), int(np.count_nonzero(np.diff(rs) != 1)) + 1 if len(rs) else 0,
                            int(self._rev[0].elapsed_time(self._rev[1]) * 1e6), self.image.meta_reset_ns(),
                            self.reset_host_ns))
        free = torch.cuda.mem_get_info()[0]
        if self.low is None or free < self.low[0]:
            self.low = (free, step.t, torch.cuda.memory_reserved(), torch.cuda.memory_allocated())
        self.roots.append(ledger)
        self.offsets.append(step.write(self.file))
        self.rows += len(step.rows)
        self.injected += step.ni
        end = time.perf_counter_ns()
        self.times.append((self.before_ns, end - start))
        self.clock.append((self.begin_ns, synced, end))
        self.intervals.append((end, self.schedule.active, self.schedule.inactive, declared(n, self.sampled), n))

    @contextlib.contextmanager
    def installed(self):
        r = self.runner
        original, inputs = r.execute_model, r._prepare_inputs

        def prepare(scheduler_output, *args, **kwargs):
            result = inputs(scheduler_output, *args, **kwargs)
            self.begin(scheduler_output)
            return result

        def execute(*args, **kwargs):
            try:
                if self.dispatch is not None:
                    dispatch.preflight(args[0] if args else kwargs.get("scheduler_output"))
                result = original(*args, **kwargs)
                self.finish()
                return result
            except BaseException:
                self.responder.abort()  # never leave a forward parked or a reply waiting
                raise
            finally:
                if self.dispatch is not None:
                    self.dispatch.published()

        entry = self.entry.installed(r) if self.entry is not None else contextlib.nullcontext()
        delayed = self.dispatch.installed(r) if self.dispatch is not None else contextlib.nullcontext()
        with (self.out / "steps.bin").open("xb") as self.file, entry, delayed:
            self.link = Link(self.out / "witness.log", self.prev, layout=self.image.layout, m=0,
                             rate_hz=self.rate, reader=False)
            self.responder.start(self.link.socket.fileno())
            r.execute_model, r._prepare_inputs = execute, prepare
            torch.cuda.reset_peak_memory_stats()
            try:
                self.start = time.perf_counter_ns()
                yield self
            finally:
                self.stop = time.perf_counter_ns()
                r.execute_model, r._prepare_inputs = original, inputs
                try:
                    self.responder.stop()
                finally:
                    self.link.close()
            self.responder.check()
        (self.out / "roots.bin").write_bytes(b"".join(self.roots))
        with (self.out / "index.bin").open("xb") as f:
            np.asarray(self.offsets, "<u8").tofile(f)
        self.stages = self.responder.stages()
        self.pauses = [None if g == -2 else int(g) for g in self.stages[:, 2]]
        # Diagnostic: host stages of each reply and the challenge's GPU time (live/reply_stages.py).
        np.save(self.out / "reply_stages.npy", self.stages)
        np.save(self.out / "resets.npy", np.asarray(self.resets, np.int64).reshape(-1, 6))
        # Diagnostic, prover clock per step: begin's start, the commit's synchronization (above), the commit's end.
        np.save(self.out / "step_clock.npy", np.asarray(self.clock, np.int64).reshape(-1, 3))
        # Diagnostic: each step's incoming KV: step, rows, chunks, GPU ns from the first copy to the last (parks
        # at its gates included).
        self.ingress = np.array([(t, rows, k, int(a.elapsed_time(b) * 1e6)) for t, rows, k, (a, b) in self.ingress],
                                np.int64).reshape(-1, 4)
        np.save(self.out / "ingress.npy", self.ingress)

    def report(self):
        log = self.out / "witness.log"
        entries = witness_log.read(log)
        receipt = witness_log.seal(entries)[1]
        st = witness_log.state(entries)
        if (st["T"] != self.t or st["pending"] or st["open"] or len(st["challenges"]) != len(self.pauses)
                or st["chain"][-1] != self.prev or st["layout"] != self.image.layout):
            raise ValueError("incomplete witness exchange")
        ms = [(c["time_reply"] - c["time_issue"]) / 1e6 for c in st["challenges"]]
        before, after = np.array(self.times).T / 1e6
        ends, act, stale, declared_bytes, n = np.asarray(self.intervals, np.int64).T
        dt = np.diff(np.r_[self.start, ends])
        # Diagnostic only. The verifier derives labels from authenticated events.
        coverage = np.column_stack((dt, act, stale, declared_bytes, n)).astype("<i8")
        with (self.out / "coverage.bin").open("xb") as f:
            coverage.tofile(f)
        avg = lambda values: float(np.average(values, weights=dt))
        stats = self.responder.stats()
        if self.dispatch is not None:
            stats.update(announced_at_import=self.dispatch.imports, announced_at_model=self.dispatch.models,
                         steps_with_gc_deferred=self.dispatch.deferred)
        if self.entry_requested:
            stats["entry_supported"] = self.entry is not None
        if self.entry is not None:
            s = self.stages
            stats.update(entry_steps=self.entry.steps, entry_waits=self.entry.waits,
                         entry_replies=int(((s[:, 1] == 1) & (s[:, 2] == 804) & (s[:, 11] == -1)).sum()))
        # after_ms: from the end of the forward's enqueue to the commit sent, so it includes the forward's tail
        # on the GPU (until the native responder, it started after a synchronization with the forward).
        return dict(receipt=receipt, commitments=self.t, rows=self.rows, injected=self.injected,
                    responder=dict(kind="native_p2" if self.combined else "native", **stats),
                    interval_bytes=coverage.nbytes, max_step_ms=float(dt.max()/1e6), step_ms=quantiles(dt/1e6),
                    reset_slots=self.schedule.reset, rate_hz=self.rate, challenges=len(ms),
                    gates=dict(Counter(str(g) for g in self.pauses)), reply_ms=quantiles(ms),
                    ingress=dict(chunk=self.image.ingress_chunk, steps=len(self.ingress),
                                 rows=int(self.ingress[:, 1].sum()), gpu_ms=quantiles(self.ingress[:, 3] / 1e6)),
                    max_reply_ms=max(ms, default=None), response_bytes=32,
                    record_bytes=self.rows*32, private_bytes=self.offsets[-1]+8*len(self.offsets)+32*self.t,
                    witness_bytes=log.stat().st_size, median_before_ms=float(np.median(before)),
                    median_after_ms=float(np.median(after)), total_before_ms=float(sum(before)),
                    total_after_ms=float(sum(after)), forward_rows=quantiles(n),
                    average_active_bytes=KV_BYTES*avg(act), average_inactive_bytes=KV_BYTES*avg(stale),
                    average_declared_bytes=avg(declared_bytes), end_memory=self.image.measure(),
                    setup_memory=self.image.memory, resets=self.reset_summary(),
                    serving_memory=dict(zip(("min_free", "min_free_step", "reserved_at_min", "allocated_at_min"),
                                            self.low or (None,)*4),
                                        peak_allocated=torch.cuda.max_memory_allocated(),
                                        peak_reserved=torch.cuda.max_memory_reserved()))

    def reset_summary(self):
        """Per step with resets: slots, runs, stream time of the KV resets before the forward (events around them),
        of the ledger and digest-array resets at the commit, and the host's time to enqueue the KV resets."""
        a = np.asarray(self.resets, np.int64).reshape(-1, 6)
        a = a[a[:, 1] > 0]
        out = dict(steps=len(a), slots=int(a[:, 1].sum()), runs=int(a[:, 2].sum()))
        for i, name in ((3, "kv_gpu_ms"), (4, "meta_gpu_ms"), (5, "kv_host_ms")):
            out[name] = quantiles(a[:, i] / 1e6) if len(a) else None
            out[name.replace("_ms", "_total_s")] = float(a[:, i].sum() / 1e9)
        return out
