"""Item 6: the host link (PCIe Gen5 x16) of one H100 NVL. Host memory: pinned, mapped (cudaHostAlloc Mapped|Portable),
allocated under numactl --membind=1 (the GPUs' NUMA node).

- copy bandwidth, pinned host <-> device, 256 MiB and 1 GiB, cudaMemcpyAsync timed by CUDA events: single copies
  after a 100 ms gap (15 rounds, interleaved) and back to back for 3 s (first 1 s dropped), 2 rounds;
- small-transfer latency: wall time of cudaMemcpyAsync + cudaStreamSynchronize, 8 B to 64 KiB, both directions
  (2,000 each, interleaved by size);
- the GPU reading mapped host memory directly: independent random 128 B and 1 KiB reads (k_rand, OPK 0) over an
  8 GiB host buffer (and 1 GiB, 64 MiB prefixes: does the region size matter?), ~2 ms launches, single and back
  to back; and a one-thread pointer chase through host memory
  (latency of one dependent 8 B load).

  python item6_host.py [--quick]
"""
import ctypes
import random
import sys
import time

import numpy as np

import nvc

GAP, EGAP, ROUNDS, CAP_S, CAP_ROUNDS, TARGET_MS = 0.1, 0.025, 15, 3.0, 2, 2.0
if "--quick" in sys.argv:
    ROUNDS, CAP_S, CAP_ROUNDS = 3, 1.5, 1
GiB, MiB = nvc.GiB, nvc.MiB
PCIE5_X16 = 32e9 * 16 / 8 * 128 / 130          # 63.0 GB/s per direction (raw link rate after 128b/130b coding)


def main():
    torch = nvc.start(__file__)
    E = nvc.ext()
    S = nvc.Sampler(0.01)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    HB = 8 * GiB
    t0 = time.time()
    hptr, dptr = E.host_alloc(HB)
    hu8 = np.ctypeslib.as_array((ctypes.c_uint8 * HB).from_address(hptr))
    hu8[::4096] = 1                                                # touch (already pinned)
    hu64 = np.ctypeslib.as_array((ctypes.c_uint64 * (HB // 8)).from_address(hptr))
    hu64[:] = np.arange(HB // 8, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    print(f"8 GiB pinned mapped host buffer ready in {time.time() - t0:.1f} s (host {hptr:#x}, device {dptr:#x})",
          flush=True)
    dbuf = torch.empty(1 * GiB, dtype=torch.uint8, device="cuda")
    vs = []
    for nb in (256 * MiB, 1 * GiB):
        for d in ("H2D", "D2H"):
            dst, src = (dbuf.data_ptr(), hptr) if d == "H2D" else (hptr, dbuf.data_ptr())
            E.copy_times(dst, src, nb, 2, 0)
            ms = float(np.median(E.copy_times(dst, src, nb, 3, 0))) / 1e6
            vs.append(nvc.V(f"copy_{d}_{nb // MiB}MiB", (lambda cp, dst=dst, src=src, nb=nb: E.copy_times(dst, src, nb, 1, 0)),
                            nb, 0, dict(item=6, kind="copy", direction=d, bytes=nb), est_ms=ms))
            print(f"copy {d} {nb // MiB} MiB: {ms:.2f} ms, {nb / ms / 1e6:.1f} GB/s (calibration)", flush=True)
    seeds = [300]
    out = torch.zeros(2048 * sms, dtype=torch.int64, device="cuda")
    for U, RG in ((128, HB), (1024, HB), (128, 1 * GiB), (128, 64 * MiB), (1024, 64 * MiB)):
        nunits = RG // U
        blocks = E.grid_threads(0, U, 0) // 256
        nth = blocks * 256
        clk = torch.zeros(blocks * 4, dtype=torch.int64, device="cuda")
        E.rand_read(U, 0, dptr, nunits, 1, 0, 1, 0, 0, out.data_ptr(), 0, 0)
        ms, f, _, _ = nvc.one(lambda _i: E.rand_read(U, 0, dptr, nunits, 4, 0, 2, 0, 0, out.data_ptr(), clk.data_ptr(), 0),
                              0.01, clk)
        iters = max(1, int(round(4 * TARGET_MS / ms)))

        def launch(cp, U=U, nunits=nunits, iters=iters):
            seeds[0] += 1
            E.rand_read(U, 0, dptr, nunits, iters, 0, seeds[0], 0, 0, out.data_ptr(), cp, 0)
        tag = f"{RG // GiB}GiB" if RG >= GiB else f"{RG // MiB}MiB"
        vs.append(nvc.V(f"mapped_rand{U}_{tag}", launch, nth * iters * 64, blocks,
                        dict(item=6, kind="mapped_random", unit_bytes=U, region_bytes=RG, iters=iters, threads=nth),
                        est_ms=TARGET_MS))
        print(f"mapped random {U} B over {tag}: iters {iters}, calib {ms:.3f} ms ({nth * 4 * 64 / ms / 1e6:.1f} GB/s)", flush=True)
    for v in vs:
        v.launch(0)
    torch.cuda.synchronize()
    nvc.single_rounds(vs, ROUNDS, GAP)
    print("single rounds done", flush=True)
    nvc.cap_rounds(vs, CAP_ROUNDS, CAP_S, S, warm_s=1.0)
    print("cap rounds done", flush=True)
    # small-transfer latency (wall time of copy + synchronize), sizes interleaved
    sizes = [8, 64, 512, 4096, 65536]
    lat = {f"{d}_{s}": [] for d in ("H2D", "D2H") for s in sizes}
    rng = random.Random(4)
    for d in ("H2D", "D2H"):
        for s in sizes:
            dst, src = (dbuf.data_ptr(), hptr) if d == "H2D" else (hptr, dbuf.data_ptr())
            E.copy_times(dst, src, s, 50, 1)
    for rep in range(20):
        order = [(d, s) for d in ("H2D", "D2H") for s in sizes]
        rng.shuffle(order)
        for d, s in order:
            dst, src = (dbuf.data_ptr(), hptr) if d == "H2D" else (hptr, dbuf.data_ptr())
            lat[f"{d}_{s}"] += E.copy_times(dst, src, s, 100, 1)
    lat = {k: nvc.stats([x / 1e3 for x in v]) for k, v in lat.items()}          # microseconds
    for k, v in lat.items():
        print(f"latency {k:10s}: median {v['median']:.2f} us (p10 {v['p10']:.2f}, p90 {v['p90']:.2f}, n {v['n']})", flush=True)
    # pointer chase through mapped host memory: 50,000 nodes at random 128 B-aligned places of the 8 GiB buffer
    nvc.assert_alone()
    g = np.random.default_rng(6)
    pos = np.unique(g.integers(0, HB // 128, size=55000))[:50000]
    g.shuffle(pos)
    idx = (pos * 16).astype(np.uint64)
    hu64[idx] = np.roll(idx, -1)
    o = torch.zeros(3, dtype=torch.int64, device="cuda")
    E.chase(1, dptr, int(idx[0]), 1000, o.data_ptr())
    ns, cyc = [], []
    steps = 5000
    for r in range(7):
        time.sleep(GAP)
        E.chase(1, dptr, int(idx[r]), steps, o.data_ptr())
        torch.cuda.synchronize()
        cyc.append(int(o[1].item()) / steps)
        ns.append(int(o[2].item()) / steps)
    chase = dict(nodes=len(pos), steps=steps, region_bytes=HB, ns_per_load=nvc.stats(ns), cycles_per_load=nvc.stats(cyc))
    print(f"host pointer chase: {np.median(ns):.0f} ns per dependent load", flush=True)
    S.stop()
    rows = []
    for v in vs:
        r = nvc.summarize(v, sms)
        for c in ("single", "cap"):
            r[c]["pct_of_pcie5_x16"] = 100 * r[c]["rate_per_s"]["median"] / PCIE5_X16
        rows.append(r)
        print(f"{v.key:22s} single {r['single']['rate_per_s']['median'] / 1e9:6.2f} GB/s | cap "
              f"{r['cap']['rate_per_s']['median'] / 1e9:6.2f} GB/s ({r['cap']['pct_of_pcie5_x16']:.1f}% of 63.0)", flush=True)
    del hu8, hu64
    E.host_free(hptr)
    nvc.write(f"item6_host_{nvc.bus_label()}.json", dict(meta=nvc.meta(__file__, notes=dict(
        gap_s=GAP, rounds=ROUNDS, cap_s=CAP_S, cap_rounds=CAP_ROUNDS, target_ms=TARGET_MS, pcie5_x16_bps=PCIE5_X16,
        numa="numactl --cpunodebind=1 --membind=1 (launcher)")), rows=rows, small_copy_latency_us=lat, host_chase=chase))


if __name__ == "__main__":
    main()
