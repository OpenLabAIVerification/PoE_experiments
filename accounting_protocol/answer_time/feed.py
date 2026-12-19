"""Time the host and stream around prefill submission. Diagnostic runs only.

Uses the same responder probes as probe_live. No edits to device functions,
no new kernels and no activity collector. Events are recycled after each
step. Keep both absolute clock domains private.
"""
from contextlib import contextmanager
import os
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import probe_live
import rowmeta

GEMM, FUSED, ATTENTION = 1, 2, 3


class Progress:
    def __init__(self):
        # Warm every event before serving. Keep one step of timing state.
        self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(2048)]
        self.stream = torch.cuda.current_stream()
        for event in self.pool:
            event.record(self.stream)
        self.pool[-1].synchronize()
        self.pending = []
        self.rows = []
        self.anchors = []
        self.step = 0

    def anchor(self, event):
        assert self.stream == torch.cuda.current_stream()
        t = time.monotonic_ns()
        event.record(self.stream)
        event.synchronize()
        return t, time.monotonic_ns()

    def begin(self, step):
        assert self.step == 0 and not self.pending
        self.step = step
        self.first = self.anchor(self.pool[0])

    def mark(self, op, gid, side):
        # Record on the same stream as the calls. No synchronization in
        # the model. Include the cost of the event API in the host bracket.
        assert self.step and torch.cuda.current_stream() == self.stream
        t0 = time.monotonic_ns()
        use = resource.getrusage(resource.RUSAGE_THREAD)
        cpu = time.thread_time_ns()
        self.pool[1+len(self.pending)].record(self.stream)
        self.pending.append((op, gid, side, t0, cpu, round(use.ru_stime*1e9),
                             use.ru_nivcsw, use.ru_nvcsw, use.ru_minflt, time.monotonic_ns()))

    def finish(self, step):
        assert self.step == step and 0 < len(self.pending) < len(self.pool)-1
        # The live worker has already synchronized and committed.
        final = self.anchor(self.pool[-1])

        def elapsed(event):
            return round(self.pool[0].elapsed_time(event)*1e6)

        self.anchors.append((step, *self.first, *final, elapsed(self.pool[-1])))
        for i, marker in enumerate(self.pending):
            self.rows.append((step, *marker, elapsed(self.pool[1+i])))
        self.pending.clear()
        self.step = 0

    def write(self, folder):
        assert not self.pending and self.step == 0
        with (folder / "progress.npz").open("xb") as f:
            np.savez(f, anchors=np.array(self.anchors, dtype=np.int64),
                     rows=np.array(self.rows, dtype=np.int64))
        print("Forward progress", len(self.anchors), "steps,", len(self.rows), "events", flush=True)

    @contextmanager
    def trace(self):
        from gemm_stop import Projections
        from prefill_fused import Fused
        from prefill_stop import PrefillStop
        project, issue, forward = Projections.project, Fused.issue, PrefillStop.forward

        def projection(obj, out, a, b, sa, sb, gid):
            self.mark(GEMM, gid, 0)
            result = project(obj, out, a, b, sa, sb, gid)
            self.mark(GEMM, gid, 1)
            return result

        def fused(obj, tuner, name, code, args, stream):
            self.mark(FUSED, -1, 0)
            result = issue(obj, tuner, name, code, args, stream)
            gid = obj.known[code, name][1]
            self.mark(FUSED, -1 if gid is None else gid, 1)
            return result

        def attention(obj, impl, layer, *args, **kwargs):
            gid = 1000*(int(layer.layer_name.split(".")[2])+1)
            self.mark(ATTENTION, gid, 0)
            result = forward(obj, impl, layer, *args, **kwargs)
            self.mark(ATTENTION, gid, 1)
            return result

        with (patch.object(Projections, "project", projection), patch.object(Fused, "issue", fused),
              patch.object(PrefillStop, "forward", attention)):
            yield


def main():
    if "prefill" not in sys.argv:
        raise ValueError("prefill only")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    files, recheck = rowmeta.src_files, rowmeta.recheck

    class Timed(online.Online):
        def begin(self, scheduler):
            self.trace_progress.begin(self.t+1)
            super().begin(scheduler)

        def finish(self):
            super().finish()
            self.trace_progress.finish(self.t)

        @contextmanager
        def installed(self):
            self.trace_progress = Progress()
            with self.trace_progress.trace(), super().installed() as live:
                yield live
            self.trace_progress.write(self.out)

    def done(meta, *args, **kwargs):
        name = "answer_time/probe_live.py --witness"
        assert name in meta["command"]
        meta["command"] = meta["command"].replace(name, "answer_time/feed.py")
        meta["stream_events"] = True
        return recheck(meta, *args, **kwargs)

    sys.argv.insert(1, "--witness")
    with (patch.object(online, "Online", Timed), patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", done)):
        probe_live.main()


if __name__ == "__main__":
    main()
