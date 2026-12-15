"""Diagnostic: does the single-launch time (CUDA events around one launch after an idle gap) include time outside the
kernel? Compares the event time with the kernel's own span (latest block end - earliest block start, globaltimer),
after a 100 ms idle gap and with no gap, for four already-gated kernels (build c8579b58d9): IMAD k_tput, streaming
read (k = 0 and MIX4 k = 4.625) and random 128 B read (k = 0) over a 16 GiB region. ~1.5-2 ms launches, 12 each.

  python diag/diag_single.py
"""
import sys, os, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import nvc


def main():
    torch = nvc.start(__file__)
    E = nvc.ext()
    p, pinv = nvc.P_MONT - 2 ** 64, nvc.PINV_MONT - 2 ** 64
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    out = torch.zeros(2048 * sms, dtype=torch.int64, device="cuda")
    RB = 16 * nvc.GiB
    region = torch.empty(RB, dtype=torch.uint8, device="cuda")
    E.fill(region.data_ptr(), RB // 8, 991)
    base = region.data_ptr()
    rng = random.Random(3)
    ks = []

    clk = torch.zeros(2048 * 4, dtype=torch.int64, device="cuda")
    b = E.tput(0, 16, 1, p, pinv, out.data_ptr(), clk.data_ptr(), 0, 0)
    torch.cuda.synchronize()
    ms = nvc.one(lambda _i: E.tput(0, 256, 2, p, pinv, out.data_ptr(), clk.data_ptr(), 0, 0), 0.01, clk)[0]
    it = max(1, int(round(256 * 2.0 / ms)))
    ks.append(("IMAD tput", b, clk, lambda cp, it=it: E.tput(0, it, 9, p, pinv, out.data_ptr(), cp, 0, 0)))

    for opk, M in ((0, 0), (4, 296)):
        b = E.grid_threads(2, 128, opk) // 256
        c = torch.zeros(b * 4, dtype=torch.int64, device="cuda")
        ms = sorted(nvc.one(lambda _i: E.stream_read(opk, base, RB, 64, M, out.data_ptr(), c.data_ptr(), 0), 0.01, c)[0]
                    for _ in range(3))[1]
        it = max(2, int(round(64 * 2.0 / ms)))
        need = b * 256 * it * 64
        assert need <= RB

        def L(cp, opk=opk, M=M, it=it, need=need):
            off = rng.randrange(0, (RB - need) // 4096 + 1) * 4096
            E.stream_read(opk, base + off, RB - off, it, M, out.data_ptr(), cp, 0)
        ks.append((f"stream opk {opk} M {M}", b, c, L))

    b = E.grid_threads(0, 128, 0) // 256
    c = torch.zeros(b * 4, dtype=torch.int64, device="cuda")
    ms = nvc.one(lambda _i: E.rand_read(128, 0, base, RB // 128, 32, 0, 2, p, pinv, out.data_ptr(), c.data_ptr(), 0), 0.01, c)[0]
    it = max(2, int(round(32 * 2.0 / ms)))
    seeds = [100]

    def LR(cp, it=it):
        seeds[0] += 1
        E.rand_read(128, 0, base, RB // 128, it, 0, seeds[0], p, pinv, out.data_ptr(), cp, 0)
    ks.append(("random 128 B", b, c, LR))
    for _, _, _, L in ks:
        L(0)
    torch.cuda.synchronize()

    rows = []
    for rep in range(12):
        nvc.assert_alone()
        for name, blocks, clk, L in ks:
            for gap in (0.1, 0.0):
                clk.zero_()
                ms, f, t0, t1 = nvc.one(lambda _i: L(clk.data_ptr()), gap, clk)
                cc = clk.cpu().numpy().reshape(-1, 4)[:blocks].astype(np.float64)
                rows.append(dict(kernel=name, gap=gap, event_ms=ms, span_ms=(cc[:, 3].max() - cc[:, 2].min()) / 1e6,
                                 mhz=f, start_spread_us=(cc[:, 2].max() - cc[:, 2].min()) / 1e3))
    for name, _, _, _ in ks:
        for gap in (0.1, 0.0):
            r = [x for x in rows if x["kernel"] == name and x["gap"] == gap]
            ev = np.array([x["event_ms"] for x in r]); sp = np.array([x["span_ms"] for x in r])
            d = 1e3 * (ev - sp)
            print(f"{name:20s} gap {gap:.1f} s: event {np.median(ev):.4f} ms, kernel span {np.median(sp):.4f} ms, "
                  f"event - span {np.median(d):.1f} us [{np.percentile(d, 10):.1f}-{np.percentile(d, 90):.1f}], "
                  f"start spread {np.median([x['start_spread_us'] for x in r]):.1f} us, "
                  f"{np.median([x['mhz'] for x in r]):.0f} MHz (n={len(r)})")
    nvc.write(f"diag_single_{nvc.bus_label()}.json", dict(meta=nvc.meta(__file__), rows=rows))


if __name__ == "__main__":
    main()
