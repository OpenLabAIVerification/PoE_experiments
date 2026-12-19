"""Brackets around listener launches and the last part of the prefill step.

Use the balanced responder and the first pause relay. This diagnostic adds
host clocks only. The witness child keeps its own timestamps and choices.
"""
from contextlib import contextmanager, nullcontext
import os
import resource
import sys
import time
from unittest.mock import patch

import numpy as np

import balance
import cycles
import relay
import responder
import rowmeta

FINAL_DOWN = 1
HEAD = 2
DESCRIPTORS = 3
GATE = 4
FINISH = 5


@contextmanager
def observe():
    import gemm_stop
    import online
    import vocabulary
    import witness_clock

    witness_clock.install(online)

    class Observed(online.Online):
        def mark(self, phase, after, size=0):
            now = time.monotonic_ns()
            cpu = time.thread_time_ns()
            ru = resource.getrusage(resource.RUSAGE_THREAD)
            self.sites.append((self.t+1, phase, after, size, now, cpu, round(ru.ru_stime*1e9),
                               ru.ru_nivcsw, ru.ru_nvcsw, ru.ru_minflt))

        def finish(self):
            self.mark(FINISH, 0)
            super().finish()
            # super() has just advanced self.t to the committed step.
            self.mark(FINISH, 1)
            self.sites[-1] = (self.t, *self.sites[-1][1:])

        @contextmanager
        def installed(self):
            self.sites = []
            projections = gemm_stop.Projections
            head = vocabulary.Vocabulary
            project, run = projections.project, head.run
            program, checkpoint = vocabulary.program, head.checkpoint

            def last(obj, out, a, b, sa, sb, gid):
                if gid != 64803:
                    return project(obj, out, a, b, sa, sb, gid)
                self.mark(FINAL_DOWN, 0, len(a))
                result = project(obj, out, a, b, sa, sb, gid)
                self.mark(FINAL_DOWN, 1, len(a))
                return result

            def vocab(obj, x, w):
                self.mark(HEAD, 0, len(x))
                result = run(obj, x, w)
                self.mark(HEAD, 1, len(x))
                return result

            def describe(*args, **kwargs):
                self.mark(DESCRIPTORS, 0)
                descriptors = program(*args, **kwargs)
                self.mark(DESCRIPTORS, 1)
                return descriptors

            def gate(obj):
                self.mark(GATE, 0)
                result = checkpoint(obj)
                self.mark(GATE, 1)
                return result

            with (patch.object(projections, "project", last), patch.object(head, "run", vocab),
                  patch.object(vocabulary, "program", describe), patch.object(head, "checkpoint", gate),
                  super().installed() as live):
                yield live
            np.savez(self.out/"launch.npz", listener=cycles.instrument.read(), sites=np.asarray(self.sites, np.int64))

    with patch.object(online, "Online", Observed):
        yield


def main():
    check = "--check-graph" in sys.argv
    if not check and "prefill" not in sys.argv or "--sampled" in sys.argv:
        raise ValueError("use --check-graph or prefill only")
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    original = responder.digest(True)
    before = balance.balanced(responder.source(True)).split(cycles.instrument.MARKER)[0]
    cycles.instrument.install()
    assert balance.balanced(responder.source(True)).split(cycles.instrument.MARKER)[0] == before
    files, recheck = rowmeta.src_files, rowmeta.recheck

    def done(meta, *args, **kw):
        base = "answer_time/balance.py"
        assert base in meta["command"]
        meta["command"] = meta["command"].replace(base, "answer_time/launch_live.py")
        meta.update(original=original, launch_observer=True)
        if not check:
            meta.update(admission_relay="first", witness_clock=True)
        return recheck(meta, *args, **kw)

    if not check:
        relay.install("first")
    with (nullcontext() if check else observe(),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__, cycles.instrument.HEADER]),
          patch.object(rowmeta, "recheck", done)):
        balance.main()


if __name__ == "__main__":
    main()
