"""Timing harness shared by the benchmarks (adapted from nvl_constants/nvc.py, copied, not imported).

single: one unit (~2 ms of GPU work: one kernel launch, or one CUDA-graph replay of a burst of panel launches) after
        >= `gap` s idle; all variants once per round in a fresh random order; `rounds` rounds. Timing: CUDA events
        around the unit; for units built from the instrumented (_clk) kernels also the kernels' own span (earliest block
        start to latest block end, globaltimer) and the SM clock (sum of block clock64 cycles / sum of block ns).
cap:    the unit back to back for >= `seconds` s (enqueued in batches; the next batch is queued before the host waits),
        one CUDA event between consecutive units; units that start after `warm` s are the steady part; NVML (10 ms)
        over the steady window: SM clock, power, power-cap flag share, energy counter. `rounds` rounds, random order.
"""
import random
import time

import numpy as np

import common

REC_INIT = None


class Variant:
    def __init__(self, key, units, nbytes, info=None, rec=None, est_ms=2.0, setup=None, cap_units=None):
        """units: list of callables, each enqueues one unit on the current stream (rotated per launch; used in single
        mode); cap_units: the same for cap mode (default: units); nbytes: bytes per unit for the rate; rec: int64[4]
        CUDA tensor written by the _clk kernels of the units (instrumented kernels; or, if info["stamped"], int64[8]
        written by two one-block stamp kernels around the unit: span = first stamp's end -> second stamp's start)."""
        self.key, self.units, self.nbytes, self.info = key, units, nbytes, dict(info or {})
        self.cap_units = cap_units or units
        self.rec, self.est_ms, self.setup = rec, est_ms, setup
        self.single, self.cap = [], []
        self.n = 0
        self.nc = 0

    def launch(self):
        self.units[self.n % len(self.units)]()
        self.n += 1

    def launch_cap(self):
        self.cap_units[self.nc % len(self.cap_units)]()
        self.nc += 1


def _rec_reset(torch, rec):
    global REC_INIT
    if REC_INIT is None:
        REC_INIT = torch.tensor([-1, 0, 0, 0] * 2, dtype=torch.int64, device="cuda")
    rec.copy_(REC_INIT[:rec.numel()])


def single_rounds(torch, vs, rounds, gap=0.12, seed=1, sampler=None):
    rng = random.Random(seed)
    for r in range(rounds):
        common.WATCH.check()
        order = vs[:]
        rng.shuffle(order)
        for v in order:
            if v.setup:
                v.setup()
            if v.rec is not None:
                _rec_reset(torch, v.rec)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            time.sleep(gap)
            t0 = time.perf_counter()
            e0.record()
            v.launch()
            e1.record()
            e1.synchronize()
            t1 = time.perf_counter()
            row = dict(round=r, event_ms=e0.elapsed_time(e1))
            if v.rec is not None:
                a = v.rec.cpu().tolist()
                if v.info.get("stamped"):                # rec[0:4] first stamp, rec[4:8] second stamp
                    row["span_ms"] = (a[4] - a[1]) / 1e6       # end of the first stamp -> start of the second
                else:
                    row["span_ms"] = (a[1] - a[0]) / 1e6
                    row["sm_mhz_kernel"] = a[2] / a[3] * 1e3 if a[3] else None
            if sampler is not None:
                w = sampler.window(t0 - 0.005, t1 + 0.005)
                row["nvml_samples"] = w.get("samples", 0)
                row["power_inst_w_mean"] = w.get("power_inst_w_mean")
                row["sm_mhz_nvml"] = w.get("sm_mhz_median")
            v.single.append(row)


def b2b(torch, launch, seconds, est_ms, sampler, warm_s=1.0):
    bsz = max(1, int(200 / max(est_ms, 1e-3)))
    ev = [torch.cuda.Event(enable_timing=True)]
    n = 0
    torch.cuda.synchronize()
    th0 = time.perf_counter()
    ev[0].record()

    def batch():
        nonlocal n
        for _ in range(bsz):
            launch()
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            ev.append(e)
            n += 1
        return len(ev) - 1
    last = batch()
    while True:
        nxt = batch()
        ev[last].synchronize()
        common.WATCH.check()
        if ev[0].elapsed_time(ev[last]) / 1e3 >= seconds:
            break
        last = nxt
    ev[-1].synchronize()
    th1 = time.perf_counter()
    time.sleep(0.25)                                 # let the energy counter pass th1
    ms = [ev[i].elapsed_time(ev[i + 1]) for i in range(n)]
    total = ev[0].elapsed_time(ev[-1]) / 1e3
    cum = np.concatenate([[0.0], np.cumsum(ms)]) / 1e3
    steady = [i for i in range(n) if cum[i] >= warm_s]
    lag = (th1 - th0) - total
    out = dict(n=n, total_s=total, steady=steady, ms=ms, host_lag_s=lag)
    if steady:
        # the GPU starts about when the host starts (queue empty before); window over the steady units
        ts0, ts1 = th0 + cum[steady[0]], th0 + cum[steady[-1] + 1]
        out["nvml"] = sampler.window(ts0, ts1)
        out["steady_s"] = ts1 - ts0
    return out


def cap_rounds(torch, vs, rounds, sampler, seconds=3.5, warm=1.0, idle_s=0.5, seed=2):
    rng = random.Random(seed)
    for r in range(rounds):
        order = vs[:]
        rng.shuffle(order)
        for v in order:
            common.WATCH.check()
            if v.setup:
                v.setup()
            torch.cuda.synchronize()
            time.sleep(idle_s)
            res = b2b(torch, v.launch_cap, seconds, v.est_ms, sampler, warm_s=warm)
            res["round"] = r
            v.cap.append(res)


def summarize(v):
    st = common.stats
    row = dict(key=v.key, bytes_per_unit=v.nbytes, **v.info)
    if v.single:
        ev = [s["event_ms"] for s in v.single]
        row["single"] = dict(n=len(ev), event_ms=st(ev), rate_event_gbs=st([v.nbytes / (m / 1e3) / 1e9 for m in ev]))
        sp = [s.get("span_ms") for s in v.single if s.get("span_ms")]
        if sp:
            row["single"]["span_ms"] = st(sp)
            row["single"]["rate_span_gbs"] = st([v.nbytes / (m / 1e3) / 1e9 for m in sp])
            row["single"]["sm_mhz_kernel"] = st([s.get("sm_mhz_kernel") for s in v.single])
            row["single"]["outside_span_us"] = st([1e3 * (s["event_ms"] - s["span_ms"]) for s in v.single
                                                   if s.get("span_ms")])
    if v.cap:
        all_ms, rounds = [], []
        for c in v.cap:
            ms = [c["ms"][i] for i in c["steady"]]
            all_ms += ms
            nv = c.get("nvml", {})
            rd = dict(round=c["round"], n_units=c["n"], n_steady=len(ms), total_s=c["total_s"],
                      steady_s=c.get("steady_s"), host_lag_s=c["host_lag_s"],
                      unit_ms_median=float(np.median(ms)) if ms else None,
                      rate_gbs_median=float(np.median([v.nbytes / (m / 1e3) / 1e9 for m in ms])) if ms else None,
                      nvml=nv)
            if "energy_j" in nv and ms:
                rd["energy_per_byte_pj"] = nv["energy_j"] / (v.nbytes * len(ms)) * 1e12
            rounds.append(rd)
        row["cap"] = dict(n=len(all_ms), unit_ms=st(all_ms), rate_gbs=st([v.nbytes / (m / 1e3) / 1e9 for m in all_ms]),
                          round_rate_medians=[r["rate_gbs_median"] for r in rounds],
                          sm_mhz_nvml=[r["nvml"].get("sm_mhz_median") for r in rounds],
                          power_w_nvml=[r["nvml"].get("power_w_median") for r in rounds],
                          power_from_energy_w=[r["nvml"].get("power_from_energy_w") for r in rounds],
                          cap_flag=[r["nvml"].get("sw_power_cap_frac") for r in rounds], rounds=rounds)
    return row
