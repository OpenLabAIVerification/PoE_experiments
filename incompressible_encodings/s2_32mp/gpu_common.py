"""Shared GPU isolation check, NVML power/energy sampler, timing harness, and cubin loader.

Select the target GPU with CUDA_VISIBLE_DEVICES (or POE_GPU_UUID for explicit UUID selection).
"""
import ctypes
import datetime
import json
import os
import platform
import random
import threading
import time

import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
GiB, MiB = 1 << 30, 1 << 20
ADV_HBM = 3.9e12
SESSION_KEY = 0x5332574549474854
_PHI = 0x9E3779B97F4A7C15
_M64 = (1 << 64) - 1

_nv = None


def nvml():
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


def verify_gpu_clean(allow_self=False):
    pv, h = nvml()
    me = os.getpid()
    procs = pv.nvmlDeviceGetComputeRunningProcesses(h)
    foreign = [p.pid for p in procs if (not allow_self or p.pid != me)]
    if foreign:
        raise RuntimeError(f"Target GPU has foreign compute process(es): {foreign}")
    if not allow_self:
        try:
            mi = pv.nvmlDeviceGetMemoryInfo(h, version=pv.nvmlMemory_v2)
            used = mi.used
        except Exception:
            used = pv.nvmlDeviceGetMemoryInfo(h).used
        if used >= 500 * MiB:
            raise RuntimeError(f"Target GPU has {used / MiB:.1f} MiB used (>= 500 MiB)")


def start_torch():
    verify_gpu_clean(allow_self=False)
    import torch
    torch.cuda.init()
    assert torch.cuda.device_count() == 1
    p = torch.cuda.get_device_properties(0)
    assert p.multi_processor_count == 132, f"Unexpected SM count {p.multi_processor_count}"
    return torch


def stats(xs):
    a = np.asarray([x for x in xs if x is not None], dtype=float)
    if a.size == 0:
        return None
    med = float(np.median(a))
    return dict(
        median=med,
        mean=float(a.mean()),
        min=float(a.min()),
        max=float(a.max()),
        p10=float(np.percentile(a, 10)),
        p90=float(np.percentile(a, 90)),
        n=int(a.size),
        spread_pct=float(100.0 * (a.max() - a.min()) / med) if med else None,
    )


class Sampler:
    """Background NVML sampling (10 ms clocks/power/temp/reasons + 2 ms total energy counter)."""

    def __init__(self, period=0.01):
        self.pv, self.h = nvml()
        self.period, self.rows, self.erows, self._stop = period, [], [], False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.te = threading.Thread(target=self._run_e, daemon=True)
        self.th.start()
        self.te.start()

    def _run(self):
        pv, h = self.pv, self.h
        fid = pv.NVML_FI_DEV_POWER_INSTANT
        while not self._stop:
            t = time.perf_counter()
            try:
                fv = pv.nvmlDeviceGetFieldValues(h, [fid])[0]
                pi = fv.value.uiVal / 1e3 if fv.nvmlReturn == 0 else float("nan")
                self.rows.append((
                    t,
                    pv.nvmlDeviceGetClockInfo(h, pv.NVML_CLOCK_SM),
                    pv.nvmlDeviceGetPowerUsage(h) / 1e3,
                    pi,
                    pv.nvmlDeviceGetTemperature(h, 0),
                    pv.nvmlDeviceGetCurrentClocksEventReasons(h),
                ))
            except Exception:
                pass
            time.sleep(self.period)

    def _run_e(self):
        pv, h = self.pv, self.h
        while not self._stop:
            t0 = time.perf_counter()
            try:
                e = pv.nvmlDeviceGetTotalEnergyConsumption(h)
                self.erows.append(((t0 + time.perf_counter()) / 2.0, e))
            except Exception:
                pass
            time.sleep(0.002)

    def energy_j(self, t0, t1):
        r = np.array(self.erows, dtype=float)
        if len(r) < 3:
            return None
        i = np.nonzero(np.diff(r[:, 1]))[0] + 1
        if len(i) < 2:
            return None
        c = np.stack([(r[i - 1, 0] + r[i, 0]) / 2.0, r[i, 1]], axis=1)
        if t0 < c[0, 0] or t1 > c[-1, 0]:
            return None
        return float(np.interp(t1, c[:, 0], c[:, 1]) - np.interp(t0, c[:, 0], c[:, 1])) / 1e3

    def window(self, t0, t1):
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        if not r:
            return dict(samples=0)
        a = np.array(r, dtype=float)
        rs = a[:, 5].astype(np.int64)
        out = dict(
            samples=len(r),
            sm_mhz_median=float(np.median(a[:, 1])),
            sm_mhz_min=float(a[:, 1].min()),
            sm_mhz_max=float(a[:, 1].max()),
            power_w_median=float(np.median(a[:, 2])),
            power_inst_w_median=float(np.nanmedian(a[:, 3])),
            power_inst_w_mean=float(np.nanmean(a[:, 3])),
            temp_c_max=float(a[:, 4].max()),
            sw_power_cap_frac=float(np.mean((rs & 0x4) != 0)),
            hw_slowdown_frac=float(np.mean((rs & 0x8) != 0)),
        )
        e = self.energy_j(t0, t1)
        if e is not None and t1 > t0:
            out["energy_j"] = e
            out["power_from_energy_w"] = e / (t1 - t0)
        return out

    def stop(self):
        self._stop = True
        self.th.join()
        self.te.join()


# ------------------------------------------------------------------ Driver API cubin loader
_cuda = None


def cuda_lib():
    global _cuda
    if _cuda is None:
        lib = ctypes.CDLL("libcuda.so.1")
        vp, u32 = ctypes.c_void_p, ctypes.c_uint
        lib.cuLaunchKernel.argtypes = [vp, u32, u32, u32, u32, u32, u32, u32, vp,
                                       ctypes.POINTER(vp), ctypes.POINTER(vp)]
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(vp), ctypes.c_char_p]
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(vp), vp, ctypes.c_char_p]
        lib.cuModuleGetFunction.restype = ctypes.c_int
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(vp), ctypes.c_int]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        lib.cuCtxSetCurrent.argtypes = [vp]
        lib.cuCtxSetCurrent.restype = ctypes.c_int
        _cuda = lib
    return _cuda


class CubinModule:
    def __init__(self, torch, cubin_path, kernel_names):
        self.torch = torch
        self.lib = cuda_lib()
        dev = ctypes.c_int()
        ctx = ctypes.c_void_p()
        assert self.lib.cuDeviceGet(ctypes.byref(dev), 0) == 0
        assert self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev.value) == 0
        assert self.lib.cuCtxSetCurrent(ctx) == 0
        self.ctx = ctx.value
        with open(cubin_path, "rb") as f:
            self._image = f.read()
        mod = ctypes.c_void_p()
        rc = self.lib.cuModuleLoadData(ctypes.byref(mod), self._image)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData({cubin_path}) failed: {rc}")
        self.mod = mod.value
        self.fns = {}
        for name in kernel_names:
            fn = ctypes.c_void_p()
            rc = self.lib.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: {rc}")
            self.fns[name] = fn.value
        self._stream = torch._C._cuda_getCurrentRawStream

    def launch(self, name, grid, block, args, smem=0):
        fn = self.fns[name]
        ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        gx, gy, gz = (grid if isinstance(grid, tuple) else (grid, 1, 1))
        bx, by, bz = (block if isinstance(block, tuple) else (block, 1, 1))
        stream = self._stream(0)
        rc = self.lib.cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}, grid={grid}, block={block}) failed: {rc}")


def base0_of(matrix_id, session_key=SESSION_KEY):
    return (int(session_key) ^ ((int(matrix_id) * _PHI) & _M64)) & _M64


def plan_rows(W, nrows, sms=132, max_steps=32):
    """Same segmentation planner as S2-64 demo/decoder/s2w/__init__.py (VEC=2, U=2, WARPS=8)."""
    sw = 2 * 32 * 2  # 128 words = 1024 B per step
    steps = -(-W // sw)
    best = None
    for s in range(min(steps, max_steps), 0, -1):
        ns = -(-steps // s)
        ss = -(-steps // ns)
        b = -(-nrows * ns // 8) / sms
        sc = b / -(-b // 1) * (1.0 if b > 1.5 else 0.7) / (1.0 + 0.15 / ss)
        if best is None or sc > best[0] + 1e-9:
            best = (sc, ns)
    nseg = max(1, min(best[1], steps))
    seg_steps = -(-steps // nseg)
    nseg = -(-steps // seg_steps)
    ntasks = nrows * nseg
    return seg_steps, nseg, -(-ntasks // 8)


def b2b_cap(torch, launch_fn, seconds, est_ms, sampler, warm_s=0.9):
    """Steady-state 400 W cap measurement: back-to-back launches >= seconds, drop warm_s, log NVML + energy."""
    bsz = max(1, min(400, int(150.0 / max(est_ms, 1e-3))))
    ev = [torch.cuda.Event(enable_timing=True)]
    n = 0
    torch.cuda.synchronize()
    th0 = time.perf_counter()
    ev[0].record()

    def enqueue_batch():
        nonlocal n
        for _ in range(bsz):
            launch_fn()
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            ev.append(e)
            n += 1
        return len(ev) - 1

    last = enqueue_batch()
    while True:
        nxt = enqueue_batch()
        ev[last].synchronize()
        verify_gpu_clean(allow_self=True)
        if ev[0].elapsed_time(ev[last]) / 1e3 >= seconds:
            break
        last = nxt
    ev[-1].synchronize()
    th1 = time.perf_counter()
    time.sleep(0.22)  # let NVML energy counter pass th1
    ms = [ev[i].elapsed_time(ev[i + 1]) for i in range(n)]
    total = ev[0].elapsed_time(ev[-1]) / 1e3
    cum = np.concatenate([[0.0], np.cumsum(ms)]) / 1e3
    steady_idx = [i for i in range(n) if cum[i] >= warm_s]
    steady_ms = [ms[i] for i in steady_idx]
    out = dict(n_units=n, n_steady=len(steady_ms), total_s=total, host_lag_s=(th1 - th0) - total,
               steady_ms=steady_ms)
    if steady_idx:
        ts0, ts1 = th0 + cum[steady_idx[0]], th0 + cum[steady_idx[-1] + 1]
        out["steady_s"] = float(ts1 - ts0)
        out["nvml"] = sampler.window(ts0, ts1)
    return out


def gpu_meta(torch):
    pv, h = nvml()
    dec = lambda s: s.decode() if isinstance(s, bytes) else s
    p = torch.cuda.get_device_properties(0)
    return dict(
        date_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        gpu=dec(pv.nvmlDeviceGetName(h)),
        sm_count=p.multi_processor_count,
        power_cap_w=pv.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3,
        sm_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_SM),
        mem_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_MEM),
        driver=dec(pv.nvmlSystemGetDriverVersion()),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
    )
