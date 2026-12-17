"""Row metadata for the pause lab (src/rowmeta.py plus the launcher's job id, with the scratch path as a placeholder),
and the GPU's SM clock and power sampled while a measurement runs."""
import os
import random
import threading
import time

import numpy as np

import rowmeta


def _clean(m):
    scratch = os.environ.get("POE_SCRATCH")
    if scratch:
        m["command"] = m["command"].replace(scratch, "<POE_SCRATCH>")
    m["job_id"] = os.environ.get("POE_JOB_ID") or m.get("job_id")
    m["board"] = os.environ.get("POE_BOARD_LABEL", "board b")   # the label of README "Reading the rows"
    return m


def meta(script, files):
    import vllm  # noqa: F401  (its version in the row)
    return _clean(rowmeta.meta(script, extra_files=files))


def recheck(m0, script, files):
    return _clean(rowmeta.recheck(m0, script, extra_files=files))


class Clocks:
    """NVML samples (every `every` s) of the SM clock and board power while `on` is set."""
    def __init__(self, every=0.1):
        import pynvml
        pynvml.nvmlInit()
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        self.nv = pynvml
        self.h = (pynvml.nvmlDeviceGetHandleByUUID(dev) if dev.startswith("GPU-")
                  else pynvml.nvmlDeviceGetHandleByIndex(0))
        self.every = every
        self.on, self.sm, self.w = False, [], []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            if self.on:
                self.sm.append(self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM))
                self.w.append(self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000)
            time.sleep(self.every)

    def summary(self):
        q = lambda a: [float(np.percentile(a, p)) for p in (5, 50, 95)] if a else None
        return dict(sm_clock_mhz_p5_p50_p95=q(self.sm), power_w_p5_p50_p95=q(self.w), samples=len(self.sm))


def paired_rounds(run, base, names, rounds, seed):
    """Interleaved, paired timing for a board whose clock drifts (at its power cap): in every round each variant, in
    a new random order, runs as base, X, X, base, and the round's ratio for X is (X + X) / (base + base), which
    cancels a drift that is linear over the four runs. run(name) -> ms. Returns the times and the per-round ratios."""
    others = [n for n in names if n != base]
    times = {n: [] for n in [base] + others}
    ratios = {n: [] for n in others}
    for r in range(rounds):
        order = list(others)
        random.Random(seed + r).shuffle(order)
        for n in order:
            b0 = run(base)
            x0 = run(n)
            x1 = run(n)
            b1 = run(base)
            times[base] += [b0, b1]
            times[n] += [x0, x1]
            ratios[n].append((x0 + x1) / (b0 + b1))
    return times, ratios


def spread(a):
    """Median, quartiles and range of a list."""
    a = np.asarray(a, dtype=float)
    return dict(median=float(np.median(a)), q25_q75=[float(np.percentile(a, 25)), float(np.percentile(a, 75))],
                min_max=[float(a.min()), float(a.max())], n=int(a.size))
