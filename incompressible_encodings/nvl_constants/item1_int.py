"""Items 1 and 2: integer throughput (GPU-wide and per SM per clock), dependent-chain latency, energy per operation.

Throughput: k_tput<OP> (kernels.cu), full grid (occupancy-limited, 256 threads per block), 4 independent chains per
thread, each launch ~2 ms. Single launches after a 100 ms idle gap (15 rounds, all ops interleaved) and back to back for
3 s (first 1 s dropped) after 1 s idle, 2 rounds interleaved. SM clock of each launch from the kernel's own
clock64 / globaltimer record.
Energy: at the cap, NVML's total-energy counter over the steady window / operations; above idle = minus the idle power
measured just before (1 s) times the window. Single launches: a separate series of launches with 25 ms gaps for >= 2 s
per op, energy of the series minus idle power x series time, divided by the operations of the series.
Latency: k_lat<OP>, one thread, one dependent chain, cycles per op from clock64 (7 launches).

  python item1_int.py [--quick]
"""
import math
import sys
import time

import numpy as np

import nvc

GAP, EGAP, ROUNDS, CAP_S, CAP_ROUNDS, TARGET_MS = 0.1, 0.025, 15, 3.0, 2, 2.0
if "--quick" in sys.argv:
    ROUNDS, CAP_S, CAP_ROUNDS = 3, 1.5, 1


def main():
    torch = nvc.start(__file__)
    E = nvc.ext()
    S = nvc.Sampler(0.01)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    p, pinv = nvc.P_MONT - 2 ** 64, nvc.PINV_MONT - 2 ** 64
    nthreads_max = 2048 * sms
    out = torch.zeros(nthreads_max, dtype=torch.int64, device="cuda")
    vs = []
    for op, name in enumerate(nvc.OPS):
        per_it = E.tput(op, 1, 0, p, pinv, 0, 0, 0, 1)             # ops per loop iteration, whole grid
        clk = torch.zeros(2048 * 4, dtype=torch.int64, device="cuda")
        blocks = E.tput(op, 16, 1, p, pinv, out.data_ptr(), clk.data_ptr(), 0, 0)
        torch.cuda.synchronize()
        ms, f, _, _ = nvc.one(lambda _i: E.tput(op, 256, 2, p, pinv, out.data_ptr(), clk.data_ptr(), 0, 0), 0.01, clk)
        iters = max(1, int(round(256 * TARGET_MS / ms)))
        v = nvc.V(name, (lambda cp, op=op, iters=iters: E.tput(op, iters, 0x77 + op, p, pinv, out.data_ptr(), cp, 0, 0)),
                  per_it * iters, blocks,
                  dict(item=1, op=name, desc=nvc.OP_DESC[name], iters=iters, blocks=blocks, threads=blocks * 256,
                       ops_per_thread_iteration=per_it // (blocks * 256)), est_ms=TARGET_MS)
        vs.append(v)
        print(f"{name:12s} blocks {blocks} ({blocks // sms}/SM), iters {iters}, calib {ms:.3f} ms at {f:.0f} MHz", flush=True)
    for v in vs:                                                   # warm-up
        v.launch(0)
    torch.cuda.synchronize()
    t0 = time.time()
    nvc.single_rounds(vs, ROUNDS, GAP)
    print(f"single rounds done in {time.time() - t0:.0f} s", flush=True)
    # single-launch energy series (per op, interleaving not needed: each series has its own idle reference)
    series = {}
    for v in vs:
        nvc.assert_alone()
        idle = nvc.idle(S, 1.0)
        n = int(math.ceil(2.0 / (EGAP + TARGET_MS / 1e3)))
        torch.cuda.synchronize()
        ta = time.perf_counter()
        for _ in range(n):
            time.sleep(EGAP)
            v.launch(0)
            torch.cuda.synchronize()
        tb = time.perf_counter()
        time.sleep(0.25)                                           # let the energy counter move past tb
        e = S.energy_j(ta, tb)
        iw = idle.get("power_from_energy_w") or idle.get("power_inst_w_mean")
        series[v.key] = dict(n=n, window_s=tb - ta, energy_j=e, idle_w=iw, idle=idle,
                             energy_per_op_j=(e / (n * v.work)) if e else None,
                             energy_above_idle_per_op_j=((e - iw * (tb - ta)) / (n * v.work)) if e and iw else None)
        print(f"{v.key:12s} single-launch series: {n} launches, {e} J over {tb - ta:.2f} s, idle {iw:.1f} W", flush=True)
    t0 = time.time()
    nvc.cap_rounds(vs, CAP_ROUNDS, CAP_S, S, warm_s=1.0, idle_s=1.0)
    print(f"cap rounds done in {time.time() - t0:.0f} s", flush=True)
    # latency
    lat = {}
    o = torch.zeros(4, dtype=torch.int64, device="cuda")
    for op, name in enumerate(nvc.OPS):
        per = E.lat(op, 1, 0, p, pinv, 0, 0, 1)
        E.lat(op, 100, 3, p, pinv, o.data_ptr(), o[2:].data_ptr(), 0)
        torch.cuda.synchronize()
        c = int(o[2].item())
        iters = max(10, int(1.5e6 / max(1.0, c / 100)))           # ~1.5 M cycles (~1 ms)
        cyc, ns = [], []
        for r in range(7):
            time.sleep(GAP)
            E.lat(op, iters, 3 + r, p, pinv, o.data_ptr(), o[2:].data_ptr(), 0)
            torch.cuda.synchronize()
            cyc.append(int(o[2].item()) / (iters * per))
            ns.append(int(o[3].item()) / (iters * per))
        lat[name] = dict(ops=iters * per, cycles_per_op=nvc.stats(cyc), ns_per_op=nvc.stats(ns),
                         implied_mhz=float(np.median(cyc) / np.median(ns) * 1e3))
        print(f"{name:12s} latency {np.median(cyc):7.2f} cycles/op ({np.median(ns):.2f} ns)", flush=True)
    S.stop()
    rows = []
    for v in vs:
        r = nvc.summarize(v, sms)
        r["single_energy_series"] = series[v.key]
        r["latency"] = lat[v.key]
        rows.append(r)
        sg, cp = r["single"], r["cap"]
        print(f"{v.key:12s} single {sg['rate_per_s']['median'] / 1e12:7.3f} Tops/s, {sg['per_sm_per_clk']['median']:7.2f}"
              f"/SM/clk @ {sg['sm_mhz']['median']:.0f} MHz | cap {cp['rate_per_s']['median'] / 1e12:7.3f} Tops/s "
              f"@ {cp['sm_mhz']['median']:.0f} MHz, {cp['rounds'][0]['nvml'].get('power_w_median', 0):.0f} W, "
              f"E {cp['energy_per_work_j']['median'] * 1e12 if cp['energy_per_work_j'] else float('nan'):.2f} pJ/op "
              f"({cp['energy_above_idle_per_work_j']['median'] * 1e12 if cp['energy_above_idle_per_work_j'] else float('nan'):.2f}"
              f" above idle)", flush=True)
    nvc.write(f"item1_int_{nvc.bus_label()}.json", dict(meta=nvc.meta(__file__, notes=dict(
        gap_s=GAP, energy_series_gap_s=EGAP, rounds=ROUNDS, cap_s=CAP_S, cap_rounds=CAP_ROUNDS, target_ms=TARGET_MS,
        montgomery_prime=str(nvc.P_MONT))), rows=rows))


if __name__ == "__main__":
    main()
