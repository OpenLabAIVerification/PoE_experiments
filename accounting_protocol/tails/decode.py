"""Time PyTorch's model graph submission in the engine thread alongside the native challenge launch."""
import contextlib
import os
import time

import numpy as np
import torch

import probe
import rowmeta


def main():
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    import online
    old = online.Online.installed
    @contextlib.contextmanager
    def measured(self):
        if self.image.public["replay"]["unit"] != "decode":
            raise ValueError("decode only")
        replay, calls = torch.cuda.CUDAGraph.replay, []
        def timed(graph, *args, **kwargs):
            t, cpu = time.monotonic_ns(), time.thread_time_ns()
            value = replay(graph, *args, **kwargs)
            calls.append((self.t + 1, t, time.monotonic_ns(), time.thread_time_ns()-cpu))
            return value
        torch.cuda.CUDAGraph.replay = timed
        try:
            with old(self) as worker:
                yield worker
        finally:
            torch.cuda.CUDAGraph.replay = replay
        np.save(self.out / "graphs.npy", np.array(calls, np.int64).reshape(-1, 4))
    online.Online.installed = measured
    files, meta = rowmeta.src_files, rowmeta.meta
    rowmeta.src_files = lambda: files() + [__file__]
    def metadata(*a, **kw):
        m = meta(*a, **kw)
        m["command"] = m["command"].replace("tails/probe.py ", "tails/decode.py ", 1)
        return m
    rowmeta.meta = metadata
    probe.main()


if __name__ == "__main__":
    main()
