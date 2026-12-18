"""Time the output allocation and flag clear inside the vocabulary setup interval.

This is an experimental prefill launcher. It calls the same vocabulary
implementation. An optional control exercises the caching allocator just
before the listener opens. No input, gate or nonce is selected here.
"""
from contextlib import contextmanager
import os
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import post_live
import rowmeta


def snapshot():
    s = torch.cuda.memory_stats_as_nested_dict()
    return (s["num_device_alloc"], s["num_device_free"], s["num_alloc_retries"],
            s["segment"]["small_pool"]["allocated"], s["segment"]["large_pool"]["allocated"],
            s["reserved_bytes"]["all"]["current"], s["allocated_bytes"]["all"]["current"])


def stamp():
    t = time.monotonic_ns()
    cpu = time.thread_time_ns()
    ru = resource.getrusage(resource.RUSAGE_THREAD)
    return t, cpu, round(ru.ru_stime*1e9), ru.ru_nivcsw, ru.ru_nvcsw, ru.ru_minflt


@contextmanager
def observe(base, inner, prime):
    import online
    import vocabulary

    with base(inner):
        class Observed(online.Online):
            @contextmanager
            def installed(self):
                observations = []
                rows = (1 << 20)//(vocabulary.WIDTH*torch.bfloat16.itemsize)
                warm = [snapshot()]
                if prime:
                    temp = torch.empty((rows, vocabulary.WIDTH), dtype=torch.bfloat16, device="cuda")
                    del temp
                warm.append(snapshot())
                with super().installed() as live:
                    head = vocabulary.Vocabulary
                    run, empty, zero = head.run, torch.empty, torch.Tensor.zero_

                    def traced(obj, x, w):
                        step = self.pending.t
                        count = len(x)

                        def output(*args, **kwargs):
                            if not args or args[0] != (count, vocabulary.WIDTH):
                                return empty(*args, **kwargs)
                            before = snapshot()
                            a = stamp()
                            result = empty(*args, **kwargs)
                            b = stamp()
                            after = snapshot()
                            observations.append((step, count, 0, *a, *b, *before, *after))
                            return result

                        def clear(t, *args, **kwargs):
                            if t is not obj.state:
                                return zero(t, *args, **kwargs)
                            a = stamp()
                            result = zero(t, *args, **kwargs)
                            b = stamp()
                            observations.append((step, count, 1, *a, *b, *([0]*14)))
                            return result

                        with patch.object(torch, "empty", output), patch.object(torch.Tensor, "zero_", clear):
                            return run(obj, x, w)

                    with patch.object(head, "run", traced):
                        yield live
                np.savez(self.out/"allocation.npz", observations=np.asarray(observations, np.int64),
                         prime=np.asarray(warm, np.int64), rows=rows, width=vocabulary.WIDTH)

        with patch.object(online, "Online", Observed):
            yield


def main():
    os.umask(0o077)
    prime = "--prime-small" in sys.argv
    if prime:
        sys.argv.remove("--prime-small")
    base, files, recheck = post_live.observe, rowmeta.src_files, rowmeta.recheck

    def done(meta, *args, **kwargs):
        name = "answer_time/post_live.py"
        assert name in meta["command"]
        selected = "answer_time/allocation.py"+(" --prime-small" if prime else "")
        meta["command"] = meta["command"].replace(name, selected)
        meta.update(allocation_observer=True, prime_small=prime)
        return recheck(meta, *args, **kwargs)

    with (patch.object(post_live, "observe", lambda inner: observe(base, inner, prime)),
          patch.object(rowmeta, "src_files", lambda: files()+[__file__]),
          patch.object(rowmeta, "recheck", done)):
        post_live.main()


if __name__ == "__main__":
    main()
