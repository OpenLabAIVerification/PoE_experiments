"""Locate long gaps after commit synchronization. Host clocks only."""
from contextlib import contextmanager, ExitStack
import os
import resource
import threading
import time
from unittest.mock import patch

import numpy as np
import torch

import launch_live
import rowmeta


@contextmanager
def observe(base):
    import online
    import state

    with base():
        class Observed(online.Online):
            @contextmanager
            def installed(self):
                samples = []
                thread = threading.get_ident()

                def mark(call, after):
                    step = self.t if self.pending is None else self.pending.t
                    wall = time.monotonic_ns()
                    cpu = time.thread_time_ns()
                    ru = resource.getrusage(resource.RUSAGE_THREAD)
                    samples.append((step, call, after, wall, cpu, round(ru.ru_stime*1e9),
                                    ru.ru_nivcsw, ru.ru_nvcsw, ru.ru_minflt))

                def timing(call, original):
                    def timed(*args, **kwargs):
                        if threading.get_ident() != thread or not self.in_finish:
                            return original(*args, **kwargs)
                        mark(call, 0)
                        result = original(*args, **kwargs)
                        mark(call, 1)
                        return result
                    return timed

                self.in_finish = False
                sites = [(self.responder, "commit"), (self.dispatch, "published"),
                         (self.image, "meta_reset_ns"), (torch.cuda, "mem_get_info"),
                         (torch.cuda, "memory_reserved"), (torch.cuda, "memory_allocated"),
                         (state.Step, "write")]
                with ExitStack() as stack:
                    for call, (target, method) in enumerate(sites):
                        stack.enter_context(patch.object(target, method, timing(call, getattr(target, method))))
                    with super().installed() as live:
                        yield live
                np.save(self.out/"post.npy", np.asarray(samples, np.int64))

            def finish(self):
                self.in_finish = True
                try:
                    super().finish()
                finally:
                    self.in_finish = False

        with patch.object(online, "Online", Observed):
            yield


def main():
    os.umask(0o077)
    base, files, recheck = launch_live.observe, rowmeta.src_files, rowmeta.recheck

    def done(meta, *args, **kwargs):
        name = "answer_time/launch_live.py"
        assert name in meta["command"]
        meta["command"] = meta["command"].replace(name, "answer_time/post_live.py")
        meta["post_observer"] = True
        return recheck(meta, *args, **kwargs)

    with (patch.object(launch_live, "observe", lambda: observe(base)),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", done)):
        launch_live.main()


if __name__ == "__main__":
    main()
