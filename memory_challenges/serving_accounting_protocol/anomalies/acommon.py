"""Shared helpers of the anomaly checks (anomalies/*.py): imports of the study's modules (read only), the NVML sampler
and row provenance of baseline/common.py, statistics with bootstrap confidence intervals, row writing.

Kernel builds go to anomalies/build/ (POE_SCRATCH must point at this folder; same source as the study's kernels)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
for p in (os.path.join(STUDY, "src"), os.path.join(STUDY, "baseline"), os.path.join(STUDY, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
assert os.path.abspath(os.environ.get("POE_SCRATCH", "")) == HERE, "set POE_SCRATCH to the anomalies folder (builds)"
import common as C  # noqa: E402  (baseline/common.py: Sampler, stats, meta, Proxy)

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def boot_ci(x, stat=np.median, n=10000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of stat(x)."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return None
    rng = np.random.default_rng(seed)
    b = stat(x[rng.integers(0, x.size, size=(n, x.size))], axis=1)
    return [float(np.percentile(b, 100 * alpha / 2)), float(np.percentile(b, 100 * (1 - alpha / 2)))]


def summ(x):
    """median, spread (min/max, p25/p75, n), 95% bootstrap CI of the median, mean and its standard error."""
    x = np.asarray(x, dtype=float)
    s = C.stats(x)
    if s is None:
        return None
    s["ci95_median"] = boot_ci(x)
    s["mean"] = float(x.mean())
    s["sem"] = float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else None
    s["ci95_mean"] = boot_ci(x, stat=np.mean)
    return s


class Sampler:
    """Background NVML sampling every `period` s: SM clock, power (NVML's averaged reading and the instantaneous field),
    GPU temperature, clock-event reasons (bit 2 = SW power cap). window(t0, t1) summarises the samples between two
    time.perf_counter() values."""

    def __init__(self, period=0.005):
        import threading
        self.pv, self.h = C.nvml()
        self.period, self.rows, self._stop = period, [], False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        pv, h = self.pv, self.h
        fid = pv.NVML_FI_DEV_POWER_INSTANT
        import time
        while not self._stop:
            t = time.perf_counter()
            try:
                fv = pv.nvmlDeviceGetFieldValues(h, [fid])[0]
                pi = fv.value.uiVal / 1e3 if fv.nvmlReturn == 0 else float("nan")
                self.rows.append((t, pv.nvmlDeviceGetClockInfo(h, pv.NVML_CLOCK_SM), pv.nvmlDeviceGetPowerUsage(h) / 1e3,
                                  pi, pv.nvmlDeviceGetTemperature(h, 0), pv.nvmlDeviceGetCurrentClocksEventReasons(h)))
            except Exception:
                pass
            time.sleep(self.period)

    def window(self, t0, t1):
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        if not r:
            return dict(samples=0)
        a = np.array(r, dtype=float)
        return dict(samples=len(r), sm_mhz_median=float(np.median(a[:, 1])), sm_mhz_min=float(a[:, 1].min()),
                    sm_mhz_max=float(a[:, 1].max()), power_w_median=float(np.median(a[:, 2])),
                    power_inst_w_median=float(np.nanmedian(a[:, 3])), power_inst_w_max=float(np.nanmax(a[:, 3])),
                    temp_c=float(np.median(a[:, 4])),
                    sw_power_cap_frac=float(np.mean((a[:, 5].astype(np.int64) & 0x4) != 0)))

    def last(self):
        return self.rows[-1] if self.rows else None

    def stop(self):
        self._stop = True
        self.th.join()


def meta(script, extra=(), notes=None):
    C.register(*extra)
    return C.meta(script, extra_files=list(extra), notes=notes)


def write_row(name, row):
    p = os.path.join(RES, name)
    with open(p, "w") as f:
        json.dump(row, f, indent=1, default=lambda o: o.hex() if isinstance(o, bytes) else str(o))
    print(f"wrote {C.rel(p)}", flush=True)
    return p
