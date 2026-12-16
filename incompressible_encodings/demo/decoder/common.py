"""Shared helpers of demo/decoder (tests and benchmarks): the GPU guard, a watchdog, the NVML sampler, provenance.

GPU guard: only PCI 07:00.0 (UUID below), selected by UUID with CUDA_DEVICE_ORDER=PCI_BUS_ID; the GPU must be free at
process start (< 1 GiB used, no compute process); a watchdog thread polls NVML every 2 s for compute processes on the
GPU that are not this process and, if one appears, stops this process (os._exit(3)) and writes VOID to the log.
NVML Xid (critical error) events stop the process too (exit 4).
"""
import datetime
import hashlib
import json
import os
import platform
import sys
import threading
import time

import numpy as np

UUID = "GPU-11"
BUS = "00000000:07:00.0"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LOGS = os.path.join(HERE, "logs")
GiB, MiB = 2 ** 30, 2 ** 20
ADV_HBM = 3.9e12
SESSION_KEY = 0x5332574549474854


def _die(code, msg):
    print(msg, flush=True)
    try:
        with open(os.path.join(LOGS, "runs.log"), "a") as f:
            f.write(f"{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1))).strftime("%Y-%m-%d %H:%M:%S CET")} pid {os.getpid()} "
                    f"{' '.join(sys.argv)}: {msg}\n")
    except Exception:
        pass
    os._exit(code)


_nv = None


def nvml():
    global _nv
    if _nv is None:
        import pynvml
        pynvml.nvmlInit()
        if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or os.environ.get("CUDA_VISIBLE_DEVICES") != UUID:
            _die(2, f"STOP: CUDA_VISIBLE_DEVICES must be {UUID} with CUDA_DEVICE_ORDER=PCI_BUS_ID")
        h = pynvml.nvmlDeviceGetHandleByUUID(UUID)
        bus = pynvml.nvmlDeviceGetPciInfo(h).busId
        bus = bus.decode() if isinstance(bus, bytes) else bus
        if bus.upper() != BUS:
            _die(2, f"STOP: {UUID} is at {bus}, expected {BUS}")
        _nv = (pynvml, h)
    return _nv


def foreign_pids():
    pv, h = nvml()
    me = os.getpid()
    return [p.pid for p in pv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid != me]


class _Watch:
    def __init__(self):
        self.th = None
        self.es = None

    def start(self, period=2.0):
        pv, h = nvml()
        try:
            self.es = pv.nvmlEventSetCreate()
            pv.nvmlDeviceRegisterEvents(h, pv.nvmlEventTypeXidCriticalError, self.es)
        except Exception as e:
            print(f"(Xid watch off: {e})", flush=True)
            self.es = None
        self.th = threading.Thread(target=self._run, args=(period,), daemon=True)
        self.th.start()

    def check(self):
        f = foreign_pids()
        if f:
            _die(3, f"STOP/VOID: foreign compute process(es) {f} on GPU 07; this run stopped itself")
        if self.es is not None:
            pv, _ = nvml()
            try:
                d = pv.nvmlEventSetWait_v2(self.es, 0)
                _die(4, f"STOP: NVML Xid event {d.eventData} on GPU 07")
            except pv.NVMLError_Timeout:
                pass
            except Exception:
                pass

    def _run(self, period):
        while True:
            time.sleep(period)
            try:
                self.check()
            except SystemExit:
                raise
            except Exception:
                pass


WATCH = _Watch()


def start(script):
    """Guard + watchdog + torch on the one visible GPU. Returns torch."""
    pv, h = nvml()
    used = pv.nvmlDeviceGetMemoryInfo(h).used
    procs = pv.nvmlDeviceGetComputeRunningProcesses(h)
    if used >= 1 << 30 or len(procs):
        _die(3, f"STOP: GPU 07 busy ({used / MiB:.0f} MiB used, {len(procs)} processes)")
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "runs.log"), "a") as f:
        f.write(f"{datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1))).strftime("%Y-%m-%d %H:%M:%S CET")} pid {os.getpid()} start "
                f"{' '.join(sys.argv)}\n")
    WATCH.start()
    import torch
    torch.cuda.init()
    assert torch.cuda.device_count() == 1
    sys.path.insert(0, HERE)
    return torch


# ---------------------------------------------------------------- statistics
def stats(xs):
    a = np.asarray([x for x in xs if x is not None], dtype=float)
    if a.size == 0:
        return None
    med = float(np.median(a))
    return dict(median=med, min=float(a.min()), max=float(a.max()), p10=float(np.percentile(a, 10)),
                p90=float(np.percentile(a, 90)), n=int(a.size),
                spread_pct=float(100 * (a.max() - a.min()) / med) if med else None)


# ---------------------------------------------------------------- NVML sampler (10 ms)
class Sampler:
    """Background NVML sampling every `period` s: perf_counter, SM clock MHz, power W (averaged), instantaneous power W,
    temperature C, clock-event reasons; and the total-energy counter (mJ) in a second thread."""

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
                self.rows.append((t, pv.nvmlDeviceGetClockInfo(h, pv.NVML_CLOCK_SM), pv.nvmlDeviceGetPowerUsage(h) / 1e3,
                                  pi, pv.nvmlDeviceGetTemperature(h, 0), pv.nvmlDeviceGetCurrentClocksEventReasons(h)))
            except Exception:
                pass
            time.sleep(self.period)

    def _run_e(self):
        pv, h = self.pv, self.h
        while not self._stop:
            t0 = time.perf_counter()
            try:
                e = pv.nvmlDeviceGetTotalEnergyConsumption(h)
                self.erows.append(((t0 + time.perf_counter()) / 2, e))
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
        c = np.stack([(r[i - 1, 0] + r[i, 0]) / 2, r[i, 1]], axis=1)
        if t0 < c[0, 0] or t1 > c[-1, 0]:
            return None
        return float(np.interp(t1, c[:, 0], c[:, 1]) - np.interp(t0, c[:, 0], c[:, 1])) / 1e3

    def window(self, t0, t1):
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        if not r:
            return dict(samples=0)
        a = np.array(r, dtype=float)
        rs = a[:, 5].astype(np.int64)
        out = dict(samples=len(r), sm_mhz_median=float(np.median(a[:, 1])), sm_mhz_min=float(a[:, 1].min()),
                   sm_mhz_max=float(a[:, 1].max()), power_w_median=float(np.median(a[:, 2])),
                   power_inst_w_median=float(np.nanmedian(a[:, 3])), power_inst_w_mean=float(np.nanmean(a[:, 3])),
                   temp_c_max=float(a[:, 4].max()), sw_power_cap_frac=float(np.mean((rs & 0x4) != 0)),
                   hw_slowdown_frac=float(np.mean((rs & 0x8) != 0)), sw_thermal_frac=float(np.mean((rs & 0x20) != 0)),
                   hw_thermal_frac=float(np.mean((rs & 0x40) != 0)))
        e = self.energy_j(t0, t1)
        if e is not None and t1 > t0:
            out["energy_j"] = e
            out["power_from_energy_w"] = e / (t1 - t0)
        return out

    def stop(self):
        self._stop = True
        self.th.join()
        self.te.join()


# ---------------------------------------------------------------- provenance
def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def meta(script, notes=None):
    import torch
    pv, h = nvml()
    dec = lambda s: s.decode() if isinstance(s, bytes) else s
    p = torch.cuda.get_device_properties(0)
    files = [script, os.path.join(HERE, "common.py"), os.path.join(HERE, "s2w", "__init__.py"),
             os.path.join(HERE, "kernels", "s2w.cu"), os.path.join(HERE, "build", "s2w.cubin")]
    row = dict(date_cet=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=1))).strftime("%Y-%m-%d %H:%M:%S CET"),
               command="python " + " ".join([os.path.relpath(os.path.abspath(script), HERE)] + sys.argv[1:]),
               sha256={os.path.relpath(f, HERE): sha(f) for f in files if os.path.exists(f)},
               gpu=dec(pv.nvmlDeviceGetName(h)), pci_bus="07", uuid=UUID, sm_count=p.multi_processor_count,
               power_cap_w=pv.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3,
               sm_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_SM),
               mem_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_MEM),
               driver=dec(pv.nvmlSystemGetDriverVersion()), python=platform.python_version(),
               torch=torch.__version__, cuda_runtime=torch.version.cuda, nvcc="13.4 (V13.4.92), -arch=sm_90a -O3")
    if notes:
        row["notes"] = notes
    return row


def write(name, obj):
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, name)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, p)
    print(f"wrote results/{name}", flush=True)
    return p
