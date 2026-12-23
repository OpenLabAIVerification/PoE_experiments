#!/usr/bin/env python3
"""
GPU isolation guard and NVML power/clock/energy sampler.
Select the target GPU with CUDA_VISIBLE_DEVICES (or POE_GPU_UUID).
"""
import os
import sys
import time
import threading
import numpy as np

MiB = 1024 * 1024

_nv = None


def init_nvml():
    global _nv
    if _nv is None:
        import pynvml
        pynvml.nvmlInit()
        uuid = os.environ.get("POE_GPU_UUID", "") or (
            os.environ.get("CUDA_VISIBLE_DEVICES", "") if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-") else ""
        )
        h = pynvml.nvmlDeviceGetHandleByUUID(uuid) if uuid else pynvml.nvmlDeviceGetHandleByIndex(0)
        _nv = (pynvml, h)
    return _nv


def check_gpu_idle_before_run():
    pv, h = init_nvml()
    me = os.getpid()
    procs = [p for p in pv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid != me]
    mem = pv.nvmlDeviceGetMemoryInfo(h, version=pv.nvmlMemory_v2)
    used_mib = mem.used / MiB
    reserved_mib = mem.reserved / MiB
    if procs:
        raise RuntimeError(f"ABORT: Foreign compute processes on target GPU: {[p.pid for p in procs]}")
    if used_mib >= 500.0 and not any(p.pid == me for p in pv.nvmlDeviceGetComputeRunningProcesses(h)):
        raise RuntimeError(f"ABORT: Target GPU has {used_mib:.1f} MiB used (>= 500 MiB) before run!")
    return dict(
        used_mib=round(used_mib, 2),
        reserved_mib=round(reserved_mib, 2),
        power_limit_w=pv.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3,
        temp_c=pv.nvmlDeviceGetTemperature(h, 0),
        sm_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_SM),
        mem_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_MEM),
    )


class NVMLSampler:
    """High-resolution NVML sampler:
      - 10 ms thread: SM clock, power (avg & instant), temperature, throttle reasons
      - 2 ms thread: total energy counter (mJ) with transition-edge interpolation -> exact J & pJ/B
    """
    def __init__(self, period=0.01):
        self.pv, self.h = init_nvml()
        self.period = period
        self.rows = []
        self.erows = []
        self._stop = False
        self._th = threading.Thread(target=self._run_stats, daemon=True)
        self._te = threading.Thread(target=self._run_energy, daemon=True)
        self._th.start()
        self._te.start()
        time.sleep(0.03)  # ensure initial samples before window

    def _run_stats(self):
        pv, h = self.pv, self.h
        fid = pv.NVML_FI_DEV_POWER_INSTANT
        while not self._stop:
            t = time.perf_counter()
            try:
                fv = pv.nvmlDeviceGetFieldValues(h, [fid])[0]
                p_inst = fv.value.uiVal / 1e3 if fv.nvmlReturn == 0 else float("nan")
                self.rows.append((
                    t,
                    pv.nvmlDeviceGetClockInfo(h, pv.NVML_CLOCK_SM),
                    pv.nvmlDeviceGetPowerUsage(h) / 1e3,
                    p_inst,
                    pv.nvmlDeviceGetTemperature(h, 0),
                    pv.nvmlDeviceGetCurrentClocksEventReasons(h),
                ))
            except Exception:
                pass
            time.sleep(self.period)

    def _run_energy(self):
        pv, h = self.pv, self.h
        while not self._stop:
            t0 = time.perf_counter()
            try:
                e = pv.nvmlDeviceGetTotalEnergyConsumption(h)
                self.erows.append(((t0 + time.perf_counter()) * 0.5, float(e)))
            except Exception:
                pass
            time.sleep(0.002)

    def energy_j(self, t0, t1):
        r = np.array(self.erows, dtype=np.float64)
        if len(r) < 3:
            return None
        diffs = np.diff(r[:, 1])
        idx = np.nonzero(diffs > 0)[0] + 1
        if len(idx) < 2:
            return None
        c = np.stack([(r[idx - 1, 0] + r[idx, 0]) * 0.5, r[idx, 1]], axis=1)
        if t0 < c[0, 0] or t1 > c[-1, 0]:
            return None
        return float(np.interp(t1, c[:, 0], c[:, 1]) - np.interp(t0, c[:, 0], c[:, 1])) / 1e3

    def window(self, t0, t1, total_bytes=None):
        time.sleep(0.15)  # ensure post-window NVML energy counter transition (~100 ms cadence)
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        if not r:
            return dict(samples=0)
        a = np.array(r, dtype=np.float64)
        rs = a[:, 5].astype(np.int64)
        p_inst_mean = float(np.nanmean(a[:, 3]))
        out = dict(
            samples=len(r),
            duration_s=round(t1 - t0, 4),
            sm_mhz_median=float(np.median(a[:, 1])),
            sm_mhz_min=float(a[:, 1].min()),
            sm_mhz_max=float(a[:, 1].max()),
            power_w_median=float(np.median(a[:, 2])),
            power_inst_w_median=float(np.nanmedian(a[:, 3])),
            power_inst_w_mean=round(p_inst_mean, 2),
            temp_c_max=float(a[:, 4].max()),
            sw_power_cap_frac=round(float(np.mean((rs & 0x4) != 0)), 3),
            hw_slowdown_frac=round(float(np.mean((rs & 0x8) != 0)), 3),
            thermal_frac=round(float(np.mean((rs & 0x60) != 0)), 3),
        )
        ej = self.energy_j(t0, t1)
        if ej is not None and t1 > t0 and ej > 10.0:
            out["energy_j"] = round(ej, 4)
            out["power_from_energy_w"] = round(ej / (t1 - t0), 2)
            out["energy_source"] = "nvml_energy_counter"
        else:
            ej = p_inst_mean * (t1 - t0)
            out["energy_j"] = round(ej, 4)
            out["power_from_energy_w"] = round(p_inst_mean, 2)
            out["energy_source"] = "nvml_power_inst_integral"
        if total_bytes and total_bytes > 0:
            out["pj_per_byte"] = round(ej * 1e12 / total_bytes, 3)
        return out

    def stop(self):
        self._stop = True
        self._th.join(timeout=1.0)
        self._te.join(timeout=1.0)
