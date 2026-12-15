"""Shared helpers of the H100 NVL constants study (nvl_constants/).

- the GPU guard: only the GPUs at PCI 87:00.0 and C4:00.0, selected by UUID; the GPU must be free when the process
  starts, and no other process may appear on it between measurement points (else STOP, exit 3);
- the kernels of kernels.cu, built with load_inline into build/;
- an NVML sampler (SM clock, power, instantaneous power, temperature, clock-event reasons, total-energy counter),
  every 10 ms, and an Xid watch (NVML critical-error events);
- timing helpers: one launch after an idle gap, and back-to-back launches for a set time (per-launch CUDA events and
  the per-block clock64 / globaltimer record of the custom kernels);
- statistics and the provenance block of every result file.
Helpers adapted (copied, not imported) from the accounting protocol's `baseline/common.py` and `anomalies/acommon.py`.
"""
import datetime
import hashlib
import json
import math
import os
import platform
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BUILD = os.path.join(HERE, "build")
ALLOWED = {"GPU-10": "00000000:87:00.0",
           "GPU-12": "00000000:C4:00.0"}
GiB, MiB = 2 ** 30, 2 ** 20
ADV_HBM = 3.9e12                                   # advertised H100 NVL HBM3 bandwidth, B/s
# Montgomery prime: the largest prime below 2^64 that is 3 mod 4 (2^64 - 189); pinv = -p^-1 mod 2^64
P_MONT = 2 ** 64 - 189
PINV_MONT = (-pow(P_MONT, -1, 2 ** 64)) % 2 ** 64
P_GOLD = 2 ** 64 - 2 ** 32 + 1
P_M61 = 2 ** 61 - 1
OPS = ["IMAD", "IMAD.WIDE", "MUL64.LO", "MUL64.HI", "MUL64.FULL", "LOP3", "IADD3", "SHF", "PRMT", "MODMUL.MONT",
       "MODMUL.GOLD", "MODMUL.M61", "IMAD+LOP3"]
OP_DESC = {
    "IMAD": "32-bit multiply-add, d = a*b + c mod 2^32 (mad.lo.u32)",
    "IMAD.WIDE": "32 x 32 -> 64-bit multiply-add, d = a*b + c (mad.wide.u32, c 64-bit)",
    "MUL64.LO": "64 x 64-bit multiply, low half, plus 64-bit add (mad.lo.u64)",
    "MUL64.HI": "64 x 64-bit multiply, high half, plus 64-bit add (mad.hi.u64)",
    "MUL64.FULL": "64 x 64 -> 128-bit multiply, both halves (mad.lo.u64 + mad.hi.u64 of the same operands)",
    "LOP3": "three-input logic, LUT 0xE8 (lop3.b32)",
    "IADD3": "three-input 32-bit add (two add.u32 -> IADD3)",
    "SHF": "32-bit funnel shift, variable amount (shf.l.wrap.b32)",
    "PRMT": "byte permute, register selector (prmt.b32)",
    "MODMUL.MONT": "64-bit Montgomery multiplication mod 2^64 - 189 (generic code, p a runtime value), fully reduced",
    "MODMUL.GOLD": "64-bit multiplication mod the Goldilocks prime 2^64 - 2^32 + 1 (special-form reduction, not canonical)",
    "MODMUL.M61": "multiplication mod the Mersenne prime 2^61 - 1 (operands < 2^62, not canonical)",
    "IMAD+LOP3": "alternating IMAD and LOP3 (one of each per step; the two use different pipes)",
}


# ---------------------------------------------------------------- guard
def visible_uuid():
    u = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID" or u not in ALLOWED:
        sys.exit(f"STOP: CUDA_VISIBLE_DEVICES must be one of the two allowed UUIDs with CUDA_DEVICE_ORDER=PCI_BUS_ID "
                 f"(got {u!r})")
    return u


_nv = None


def nvml():
    """(pynvml, handle) of the one visible GPU, checked to be at an allowed PCI bus id."""
    global _nv
    if _nv is None:
        import pynvml
        pynvml.nvmlInit()
        u = visible_uuid()
        h = pynvml.nvmlDeviceGetHandleByUUID(u)
        bus = pynvml.nvmlDeviceGetPciInfo(h).busId
        bus = bus.decode() if isinstance(bus, bytes) else bus
        if bus.upper() != ALLOWED[u].upper():
            sys.exit(f"STOP: UUID {u} is at bus {bus}, expected {ALLOWED[u]}")
        _nv = (pynvml, h)
    return _nv


def bus_label():
    return ALLOWED[visible_uuid()].split(":")[1]          # "87" or "C4"


def assert_free():
    """At process start (before CUDA init): < 1 GiB used and no compute process on the GPU."""
    pv, h = nvml()
    used = pv.nvmlDeviceGetMemoryInfo(h).used
    procs = pv.nvmlDeviceGetComputeRunningProcesses(h)
    if used >= 1 << 30 or len(procs):
        print(f"STOP: GPU {bus_label()} busy ({used / MiB:.0f} MiB used, {len(procs)} processes)", flush=True)
        sys.exit(3)


def assert_alone():
    """Between measurement points: no compute process other than this one on the GPU."""
    pv, h = nvml()
    others = [p.pid for p in pv.nvmlDeviceGetComputeRunningProcesses(h) if p.pid != os.getpid()]
    if others:
        print(f"STOP: another process appeared on GPU {bus_label()} ({len(others)} processes); stopping", flush=True)
        sys.exit(3)
    XID.check()


class _Xid:
    """NVML critical-error (Xid) events on the GPU; check() raises SystemExit(4) if one arrived."""

    def __init__(self):
        self.es, self.err = None, None

    def start(self):
        try:
            pv, h = nvml()
            self.es = pv.nvmlEventSetCreate()
            pv.nvmlDeviceRegisterEvents(h, pv.nvmlEventTypeXidCriticalError, self.es)
        except Exception as e:                       # not fatal: noted in the result file
            self.es, self.err = None, f"{type(e).__name__}: {e}"

    def check(self):
        if self.es is None:
            return
        pv, _ = nvml()
        try:
            d = pv.nvmlEventSetWait_v2(self.es, 0)
        except pv.NVMLError_Timeout:
            return
        except Exception:
            return
        print(f"STOP: NVML Xid event {d.eventData} on GPU {bus_label()}", flush=True)
        sys.exit(4)


XID = _Xid()


# ---------------------------------------------------------------- statistics
def stats(xs):
    a = np.asarray([x for x in xs if x is not None], dtype=float)
    if a.size == 0:
        return None
    med = float(np.median(a))
    return dict(median=med, min=float(a.min()), max=float(a.max()), p10=float(np.percentile(a, 10)),
                p90=float(np.percentile(a, 90)), n=int(a.size),
                spread_pct=float(100 * (a.max() - a.min()) / med) if med else None,
                iqr_pct=float(100 * (np.percentile(a, 75) - np.percentile(a, 25)) / med) if med else None)


# ---------------------------------------------------------------- NVML sampler
class Sampler:
    """Background NVML sampling. Thread 1, every `period` s: perf_counter, SM clock (MHz), power (NVML's averaged
    reading, W), instantaneous power (W), temperature (C), clock-event reasons. Thread 2: the total-energy counter (mJ)
    as fast as it can be read (one read takes ~7 ms on this node; the counter itself moves every ~100 ms), stamped with
    the midpoint of the read."""
    COLS = ["t", "sm_mhz", "power_w", "power_inst_w", "temp_c", "reasons"]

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

    def _changes(self):
        """(time, value) at each counter update: the update happened between two reads; time = their midpoint."""
        r = np.array(self.erows, dtype=float)
        if len(r) < 3:
            return None
        i = np.nonzero(np.diff(r[:, 1]))[0] + 1
        if len(i) < 2:
            return None
        return np.stack([(r[i - 1, 0] + r[i, 0]) / 2, r[i, 1]], axis=1)

    def energy_j(self, t0, t1):
        """Energy between two perf_counter times, J: the counter's update points, linear in between."""
        c = self._changes()
        if c is None or t0 < c[0, 0] or t1 > c[-1, 0]:
            return None
        return float(np.interp(t1, c[:, 0], c[:, 1]) - np.interp(t0, c[:, 0], c[:, 1])) / 1e3

    def window(self, t0, t1, raw=False):
        r = [x for x in self.rows if t0 <= x[0] <= t1]
        if not r:
            return dict(samples=0)
        a = np.array(r, dtype=float)
        rs = a[:, 5].astype(np.int64)
        out = dict(samples=len(r), sm_mhz_median=float(np.median(a[:, 1])), sm_mhz_min=float(a[:, 1].min()),
                   sm_mhz_max=float(a[:, 1].max()), power_w_median=float(np.median(a[:, 2])),
                   power_inst_w_median=float(np.nanmedian(a[:, 3])), power_inst_w_mean=float(np.nanmean(a[:, 3])),
                   power_inst_w_max=float(np.nanmax(a[:, 3])),
                   temp_c_median=float(np.median(a[:, 4])), temp_c_max=float(a[:, 4].max()),
                   sw_power_cap_frac=float(np.mean((rs & 0x4) != 0)), hw_slowdown_frac=float(np.mean((rs & 0x8) != 0)),
                   sw_thermal_frac=float(np.mean((rs & 0x20) != 0)), hw_thermal_frac=float(np.mean((rs & 0x40) != 0)),
                   hw_power_brake_frac=float(np.mean((rs & 0x80) != 0)))
        e = self.energy_j(t0, t1)
        if e is not None and t1 > t0:
            out["energy_j"] = e
            out["power_from_energy_w"] = e / (t1 - t0)
        if raw:   # every sample of the window (t relative to t0)
            out["raw"] = dict(cols=self.COLS, rows=[[round(x[0] - t0, 4), x[1], round(x[2], 2), round(x[3], 2), x[4],
                                                     int(x[5])] for x in r],
                              energy_cols=["t", "energy_mj"],
                              energy=[[round(t - t0, 4), int(e)] for t, e in self.erows if t0 - 0.2 <= t <= t1 + 0.2])
        return out

    def stop(self):
        self._stop = True
        self.th.join()
        self.te.join()


def idle(sampler, seconds=1.0):
    """Idle (context held, nothing running) for `seconds`; returns the window over its second half."""
    import torch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    time.sleep(seconds)
    t1 = time.perf_counter()
    return sampler.window(t0 + (t1 - t0) / 2, t1)


# ---------------------------------------------------------------- kernels
_ext = None
CPP = r"""
#include <vector>
int64_t tput(int64_t op, int64_t iters, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t clk, int64_t blocks, int64_t query);
int64_t lat(int64_t op, int64_t iters, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t cyc, int64_t query);
int64_t rand_read(int64_t U, int64_t opk, int64_t base, int64_t nunits, int64_t iters, int64_t M, int64_t seed, int64_t p, int64_t pinv, int64_t out, int64_t clk, int64_t blocks);
int64_t grid_threads(int64_t kind, int64_t U, int64_t opk);
int64_t bulk(int64_t base, int64_t n16, int64_t out, int64_t clk, int64_t blocks);
int64_t stream_read(int64_t opk, int64_t base, int64_t avail_bytes, int64_t iters, int64_t M, int64_t out, int64_t clk, int64_t blocks);
void chase(int64_t host, int64_t nodes, int64_t start, int64_t steps, int64_t out);
void fill(int64_t ptr, int64_t n64, int64_t seed);
std::vector<int64_t> host_alloc(int64_t bytes);
void host_free(int64_t h);
std::vector<double> copy_times(int64_t dst, int64_t src, int64_t bytes, int64_t reps, int64_t sync_each);
"""
FUNCS = ["tput", "lat", "rand_read", "grid_threads", "bulk", "stream_read", "chase", "fill", "host_alloc", "host_free", "copy_times"]
KSRC = os.path.join(HERE, "kernels.cu")
_KSHA = None


def ext(verbose=False):
    global _ext, _KSHA
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
        with open(KSRC, "rb") as f:
            raw = f.read()
        _KSHA = hashlib.sha256(raw).hexdigest()
        register(KSRC)
        tag = _KSHA[:10]
        bdir = os.path.join(BUILD, f"k_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _ext = load_inline(name=f"nvlk_{tag}", cpp_sources=CPP, cuda_sources=raw.decode(), functions=FUNCS,
                           extra_cuda_cflags=["-O3", "-lineinfo", "-Xptxas=-v"], build_directory=bdir, verbose=verbose)
    return _ext


def build_dir():
    with open(KSRC, "rb") as f:
        return os.path.join(BUILD, f"k_{hashlib.sha256(f.read()).hexdigest()[:10]}")


def clock_mhz(clk_np):
    """Per-block (c0, c1, t0, t1) rows -> median SM clock during the launch, MHz (None if unset)."""
    c = clk_np.reshape(-1, 4).astype(np.float64)
    dt = c[:, 3] - c[:, 2]
    ok = dt > 0
    if not ok.any():
        return None
    return float(np.median((c[ok, 1] - c[ok, 0]) / dt[ok] * 1e3))


# ---------------------------------------------------------------- timing
def span_ms(clk_np):
    """Per-block (c0, c1, t0, t1) rows -> the kernel's own span, earliest block start to latest block end, ms."""
    c = clk_np.reshape(-1, 4).astype(np.float64)
    ok = (c[:, 3] - c[:, 2]) > 0
    if not ok.any():
        return None
    return float((c[ok, 3].max() - c[ok, 2].min()) / 1e6)


def one(launch, gap, clk=None):
    """Idle `gap` s, then one launch; returns (kernel ms by CUDA events, SM MHz from the kernel's clock record or
    None, host perf_counter start, end)."""
    import torch
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    time.sleep(gap)
    t0 = time.perf_counter()
    e0.record()
    launch(None)
    e1.record()
    e1.synchronize()
    t1 = time.perf_counter()
    f = None
    if clk is not None:
        f = clock_mhz(clk.cpu().numpy())
    return e0.elapsed_time(e1), f, t0, t1


def b2b(launch, seconds, est_ms, blocks=0, sampler=None, warm_s=1.0, raw=True):
    """Launches back to back for at least `seconds` of kernel time (one CUDA event between consecutive launches).
    Enqueued in batches of ~0.2 s; the next batch is enqueued before the host waits for the previous one, so the GPU
    does not idle. blocks > 0: each launch gets its own clock-record row (the last `cap` launches keep theirs).
    Returns per-launch ms, per-launch SM MHz (None where not kept), the steady part (launches that start after
    warm_s of cumulative kernel time) and its NVML window."""
    import torch
    bsz = max(1, int(0.2e3 / max(est_ms, 1e-3)))
    cap = max(64, int(3 * seconds * 1e3 / max(est_ms, 1e-3)))
    pool = torch.zeros((cap, blocks * 4), dtype=torch.int64, device="cuda") if blocks else None
    ev = [torch.cuda.Event(enable_timing=True)]
    n = 0
    torch.cuda.synchronize()
    th0 = time.perf_counter()
    ev[0].record()

    def batch():
        nonlocal n
        for _ in range(bsz):
            launch(pool[n % cap].data_ptr() if pool is not None else 0)
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            ev.append(e)
            n += 1
        return len(ev) - 1
    last = batch()
    while True:
        nxt = batch()
        ev[last].synchronize()
        if ev[0].elapsed_time(ev[last]) / 1e3 >= seconds:
            break
        last = nxt
    ev[-1].synchronize()
    th1 = time.perf_counter()
    if sampler is not None:
        time.sleep(0.25)                         # the energy counter moves every ~100 ms: let it pass th1
    ms = [ev[i].elapsed_time(ev[i + 1]) for i in range(n)]
    total = ev[0].elapsed_time(ev[-1]) / 1e3
    f = None
    if pool is not None:
        cp = pool.cpu().numpy()
        f = [clock_mhz(cp[i % cap]) if i >= n - cap else None for i in range(n)]
    cum = np.concatenate([[0.0], np.cumsum(ms)]) / 1e3
    steady = [i for i in range(n) if cum[i] >= warm_s]
    lag = (th1 - th0) - total                    # host time not covered by the GPU span (launch latency, sync)
    out = dict(n=n, total_s=total, ms=ms, mhz=f, steady=steady, host_t0=th0, host_t1=th1, host_lag_s=lag)
    if sampler is not None and steady:
        # GPU start ~ host start (+ launch latency); window over the steady launches
        ts0, ts1 = th0 + cum[steady[0]], th0 + cum[steady[-1] + 1]
        out["nvml"] = sampler.window(ts0, ts1, raw=raw)
        out["nvml_whole"] = sampler.window(th0, th1)
        out["steady_s"] = ts1 - ts0
    return out


def reps_for(seconds, est_ms):
    return max(1, int(math.ceil(seconds * 1e3 / max(est_ms, 1e-3))))


# ---------------------------------------------------------------- provenance
_HASHES = {}


def register(*paths):
    for f in paths:
        p = os.path.abspath(f)
        if p not in _HASHES and os.path.exists(p):
            with open(p, "rb") as fh:
                _HASHES[p] = hashlib.sha256(fh.read()).hexdigest()


register(__file__, sys.argv[0] if sys.argv and sys.argv[0].endswith(".py") else __file__)


def rel(p):
    r = os.path.relpath(os.path.abspath(p), HERE)
    return r if not r.startswith("..") else "<ABS>/" + os.path.basename(p)


def meta(script, notes=None):
    import torch
    pv, h = nvml()
    dec = lambda s: s.decode() if isinstance(s, bytes) else s
    register(script)
    p = torch.cuda.get_device_properties(0)
    try:
        link = dict(gen=pv.nvmlDeviceGetCurrPcieLinkGeneration(h), width=pv.nvmlDeviceGetCurrPcieLinkWidth(h),
                    max_gen=pv.nvmlDeviceGetMaxPcieLinkGeneration(h), max_width=pv.nvmlDeviceGetMaxPcieLinkWidth(h))
    except Exception:
        link = None
    row = dict(date_utc=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               command="python " + " ".join([rel(script)] + [a if not os.path.isabs(a) else rel(a) for a in sys.argv[1:]]),
               script_sha256={rel(f): s for f, s in _HASHES.items()},
               gpu=dec(pv.nvmlDeviceGetName(h)), pci_bus=bus_label(), sm_count=p.multi_processor_count,
               l2_bytes=getattr(p, "L2_cache_size", None),
               memory_total_mib=pv.nvmlDeviceGetMemoryInfo(h).total / MiB,
               power_cap_w=pv.nvmlDeviceGetEnforcedPowerLimit(h) / 1e3,
               power_cap_default_w=pv.nvmlDeviceGetPowerManagementDefaultLimit(h) / 1e3,
               sm_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_SM),
               mem_clock_max_mhz=pv.nvmlDeviceGetMaxClockInfo(h, pv.NVML_CLOCK_MEM),
               pcie_link=link, driver=dec(pv.nvmlSystemGetDriverVersion()), python=platform.python_version(),
               torch=torch.__version__, cuda_runtime=torch.version.cuda, numpy=np.__version__,
               nvcc="13.4 (V13.4.92)", xid_watch=("on" if XID.es is not None else f"off ({XID.err})"))
    if notes:
        row["notes"] = notes
    return row


def write(name, obj):
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, name)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.hex() if isinstance(o, bytes) else str(o))
    os.replace(tmp, p)
    print(f"wrote {rel(p)}", flush=True)
    return p


def start(script):
    """Common start of a measuring script: guard, free check, Xid watch, CUDA init, the kernels."""
    visible_uuid()
    assert_free()
    XID.start()
    import torch
    torch.cuda.init()
    assert torch.cuda.device_count() == 1, "exactly one visible GPU"
    return torch


# ---------------------------------------------------------------- measured variants (shared by the item scripts)
class V:
    """One measured variant. launch(clk_ptr) enqueues one launch (clk_ptr = 0: no clock record); work = units of work
    per launch (operations or bytes); blocks = grid blocks of the custom kernel (0: none, e.g. cuBLAS); info: fields
    copied into the row."""

    def __init__(self, key, launch, work, blocks, info, est_ms):
        import torch
        self.key, self.launch, self.work, self.blocks, self.info, self.est_ms = key, launch, work, blocks, info, est_ms
        self.clk = torch.zeros(blocks * 4, dtype=torch.int64, device="cuda") if blocks else None
        self.single, self.cap = [], []


def single_rounds(vs, rounds, gap, seed=1):
    """`rounds` rounds; each round every variant once, in a fresh random order, each launch after `gap` s idle."""
    rng = __import__("random").Random(seed)
    for r in range(rounds):
        assert_alone()
        order = vs[:]
        rng.shuffle(order)
        for v in order:
            ms, f, t0, t1 = one(lambda _i, v=v: v.launch(v.clk.data_ptr() if v.clk is not None else 0), gap, clk=v.clk)
            sp = span_ms(v.clk.cpu().numpy()) if v.clk is not None else None
            v.single.append(dict(ms=ms, mhz=f, round=r, span_ms=sp))


def cap_rounds(vs, rounds, seconds, sampler, warm_s=1.0, idle_s=0.0, seed=2, raw=True):
    """`rounds` rounds; each round every variant (random order) back to back for `seconds` s (launch count from its
    estimated time), optionally after `idle_s` s idle (idle power measured over the second half)."""
    import torch
    rng = __import__("random").Random(seed)
    for r in range(rounds):
        order = vs[:]
        rng.shuffle(order)
        for v in order:
            assert_alone()
            idle_w = idle(sampler, idle_s) if idle_s > 0 else None
            res = b2b(v.launch, seconds, v.est_ms, v.blocks, sampler, warm_s=warm_s, raw=raw)
            res["round"], res["idle"] = r, idle_w
            v.cap.append(res)


def summarize(v, sms):
    """Row of a variant: single-launch and at-cap statistics of time, rate (work/s), SM clock, work per SM per clock,
    energy per unit of work (at the cap; total and above idle)."""
    row = dict(key=v.key, work_per_launch=v.work, **v.info)
    if v.single:
        ev = [s["ms"] for s in v.single]
        f = [s["mhz"] for s in v.single]
        span = [s.get("span_ms") for s in v.single]
        kern = all(x for x in span)
        ms = span if kern else ev            # the rate uses the kernel's own span where the kernel records it
        rate = [v.work / (m / 1e3) for m in ms]
        row["single"] = dict(n=len(ms), timing="kernel span (globaltimer)" if kern else "CUDA events",
                             launch_ms=stats(ev), rate_per_s=stats(rate), sm_mhz=stats(f),
                             per_sm_per_clk=stats([v.work / (m / 1e3) / (x * 1e6) / sms for m, x in zip(ms, f) if x])
                             if any(f) else None)
        if kern:
            row["single"]["kernel_ms"] = stats(span)
            row["single"]["outside_kernel_us"] = stats([1e3 * (a - b) for a, b in zip(ev, span)])
            row["single"]["rate_event_per_s"] = stats([v.work / (m / 1e3) for m in ev])
    if v.cap:
        all_ms, all_f, all_fp, rounds = [], [], [], []      # all_fp: clock per launch, aligned with all_ms
        for c in v.cap:
            st = c["steady"]
            ms = [c["ms"][i] for i in st]
            f = [c["mhz"][i] for i in st if c["mhz"][i] is not None] if c["mhz"] else []
            all_ms += ms
            all_f += f
            all_fp += [c["mhz"][i] for i in st] if c["mhz"] else [None] * len(st)
            rd = dict(round=c["round"], n_launches=c["n"], n_steady=len(st), total_s=c["total_s"],
                      steady_s=c.get("steady_s"), host_lag_s=c["host_lag_s"],
                      rate_median=float(np.median([v.work / (m / 1e3) for m in ms])) if ms else None,
                      sm_mhz_kernel_median=float(np.median(f)) if f else None, nvml=c.get("nvml"),
                      nvml_whole=c.get("nvml_whole"), idle=c.get("idle"))
            nv = c.get("nvml") or {}
            if "energy_j" in nv and ms:
                work = v.work * len(st)
                rd["energy_j"] = nv["energy_j"]
                rd["energy_per_work_j"] = nv["energy_j"] / work
                idle_w = None
                if c.get("idle"):
                    idle_w = c["idle"].get("power_from_energy_w") or c["idle"].get("power_inst_w_mean")
                if idle_w is not None and c.get("steady_s"):
                    rd["idle_w"] = idle_w
                    rd["energy_above_idle_per_work_j"] = (nv["energy_j"] - idle_w * c["steady_s"]) / work
            rounds.append(rd)
        rate = [v.work / (m / 1e3) for m in all_ms]
        row["cap"] = dict(n=len(all_ms), launch_ms=stats(all_ms), rate_per_s=stats(rate),
                          sm_mhz=stats(all_f) if all_f else None,
                          per_sm_per_clk=stats([v.work / (m / 1e3) / (x * 1e6) / sms for m, x in zip(all_ms, all_fp) if x])
                          if all_f else None,
                          round_rate_medians=[r["rate_median"] for r in rounds], rounds=rounds)
        e = [r["energy_per_work_j"] for r in rounds if "energy_per_work_j" in r]
        ea = [r["energy_above_idle_per_work_j"] for r in rounds if "energy_above_idle_per_work_j" in r]
        row["cap"]["energy_per_work_j"] = stats(e) if e else None
        row["cap"]["energy_above_idle_per_work_j"] = stats(ea) if ea else None
    return row
