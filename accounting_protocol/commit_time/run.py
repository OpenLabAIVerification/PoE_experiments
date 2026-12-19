"""Measure the unchanged live commitment calls in place. Use tails/warm.py arguments and live/job.sh."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tails"))
import rowmeta
import warm


class Calls:
    """Only the live Image instance uses this proxy. Keys, tensors and launch arguments pass through."""
    def __init__(self, image):
        self.image = image
        self.original = image.ext
        self.incoming, self.new, self.ledger = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(3)]
        for pair in (self.incoming, self.new, self.ledger):
            for event in pair:
                event.record()
        torch.cuda.current_stream().synchronize()

    def __getattr__(self, name):
        return getattr(self.original, name)

    def records(self, *args):
        # The imported records use the expanded zero output. A single imported
        # row need not have stride zero, so identify the tensor by pointer.
        hidden = args[4]
        incoming = hidden.data_ptr() == self.image.zero.data_ptr()
        pair = self.incoming if incoming else self.new
        self.calls.append((incoming, len(hidden)))
        pair[0].record()
        self.original.records(*args)
        pair[1].record()

    def root(self, *args):
        if args[:2] != (self.image.led.data_ptr(), self.image.led.nbytes):
            raise RuntimeError("unexpected root during live commit")
        self.roots += 1
        self.ledger[0].record()
        self.original.root(*args)
        self.ledger[1].record()

    def collect(self, step, host_chain_ns):
        ni, n = step.ni, len(step.rows) - step.ni
        expected = ([(True, ni)] if ni else []) + [(False, n)]
        if self.calls != expected or self.roots != 1:
            raise RuntimeError("unexpected record dispatch")
        # Image.commit has already synchronized the stream. The events can
        # be read here and safely reused by the next step.
        def ns(a, b):
            return round(a.elapsed_time(b) * 1e6)
        reset = self.image._mev
        return dict(step=step.t, forward=n, incoming=ni, reset_slots=len(step.rs),
                    meta_ns=ns(*reset),
                    headers_ns=ns(reset[1], (self.incoming if ni else self.new)[0]),
                    incoming_ns=ns(*self.incoming) if ni else 0,
                    between_ns=ns(self.incoming[1], self.new[0]) if ni else 0,
                    forward_ns=ns(*self.new),
                    copy_ns=ns(self.new[1], self.ledger[0]),
                    ledger_ns=ns(*self.ledger), stream_ns=ns(reset[0], self.ledger[1]),
                    host_chain_ns=host_chain_ns)


def main():
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online

    class Timed(online.Online):
        @contextlib.contextmanager
        def installed(self):
            self.samples = []
            self.timer = Calls(self.image)
            self.image.ext = self.timer
            try:
                with super().installed() as live:
                    yield live
            finally:
                self.image.ext = self.timer.original
            with (self.out / "timings.json").open("x") as f:
                json.dump(self.samples, f)

        def finish(self):
            timer, step = self.timer, self.pending
            timer.calls, timer.roots = [], 0
            chain = step.commit
            def measured(*args):
                start = time.perf_counter_ns()
                result = chain(*args)
                self.chain_ns = time.perf_counter_ns() - start
                return result
            step.commit = measured
            try:
                super().finish()
            finally:
                del step.commit
            self.samples.append(timer.collect(step, self.chain_ns))

    online.Online = Timed
    files, meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: files() + [__file__]
    def metadata(*a, **kw):
        m = meta(*a, **kw)
        m["command"] = m["command"].replace("tails/warm.py ", "commit_time/run.py ", 1)
        return m
    rowmeta.meta = metadata
    warm.main()


if __name__ == "__main__":
    main()
